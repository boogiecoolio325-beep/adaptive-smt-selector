"""Prepare a family-disjoint development table and a label-free test table per archive."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import subprocess
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import ijson
import numpy as np
from sklearn.model_selection import GroupKFold

from smtselect.data import DATASET, DATASET_2026, digest, download, timed_features, unpack_selected
from smtselect.features import FEATURES

ROOT = Path("studies/isolated")
TEST_FAMILIES = {"20170427-VeryMax", "20220315-MathProblems", "leipzig", "UltimateLassoRanker", "LCTES"}
SOURCES = {"cav25": (300., ("z3", "cvc5", "yices2-new")), "comp24": (1200., ("Z3-alpha", "cvc5", "Yices2"))}
FORMULA = ("https://zenodo.org/records/11061097/files/QF_NIA.tar.zst",
           "d2dda4221c0a7a513346617b56aebbfd0127acb2f1353708da52837eea22c5e7")
COMP = ("https://raw.githubusercontent.com/SMT-COMP/smt-comp.github.io/"
        "15f8f5497f350a0e04ec8a4cce54af8bade45fec/data/results-sq-2024.json.gz",
        "bd2208c644b2f18520f08df49a797e2f8dbf1a829004c7eab76b4500b8cb5e99")
CAV_HASHES = {"cvc5": "fddac7053033f0ed01c7764e15d9928cd57a18d9dd45410b31564556dbde475b",
              "yices2-new": "17534176d66b9a03b03c5cf2580fc15a96e917a7a67066d763b07701a1355a66",
              "z3": "2590a100d42c260fcb341dc102bcd8ff5f431ef6c675b6ea165e534a9974c433"}
META = ["instance", "family", "formula_sha256", "structure_sha256", "feature_s", *FEATURES]
VALID = {"sat", "unsat"}


def read_table(path):
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt", newline="", encoding="utf-8") as src:
        return list(csv.DictReader(src))


@contextmanager
def writer(path, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with (path.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz,
          io.TextIOWrapper(gz, encoding="utf-8", newline="") as out):
        table = csv.DictWriter(out, fields)
        table.writeheader()
        yield table


def put_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def fingerprint(row):
    values = [format(float(row[f]), ".10g") for f in FEATURES if f != "formula_bytes"]
    return hashlib.sha256("|".join(values).encode()).hexdigest()


def identity(row):
    return row["instance"], row["formula_sha256"], row["structure_sha256"]


class Identities:
    def __init__(self):
        self.sets = [set() for _ in range(3)]

    def matches(self, row):
        return any(v in seen for v, seen in zip(identity(row), self.sets))

    def add(self, row):
        for v, seen in zip(identity(row), self.sets):
            seen.add(v)


def history():
    all_old, old_test = Identities(), Identities()
    for table, predictions in [(DATASET, Path("results/test_predictions.csv")),
                               (DATASET_2026, Path("results/external_2026/test_predictions.csv"))]:
        held = {r["instance"] for r in read_table(predictions)}
        for row in read_table(table):
            row["structure_sha256"] = fingerprint(row)
            all_old.add(row)
            if row["instance"] in held:
                old_test.add(row)
    return all_old, old_test


def records(source, cache, selected=None):
    """With selected=None only membership is returned; result fields are never inspected."""
    limit, solvers = SOURCES[source]
    found = {s: {} for s in solvers}
    if source == "cav25":
        for solver in solvers:
            path = cache / "logs/nia" / f"{solver}.json.zst"
            if digest(path) != CAV_HASHES[solver]:
                raise ValueError(f"CAV source hash mismatch: {path}")
            with subprocess.Popen(["zstd", "-dc", path], stdout=subprocess.PIPE) as proc:
                archive = json.load(proc.stdout)
                if proc.wait() or archive["preamble"]["program"] != solver:
                    raise ValueError(f"invalid CAV log: {path}")
            for key, run in archive["stats"].items():
                prefix = "smtlib/QF_NIA/"
                if not key.startswith(prefix):
                    raise ValueError(key)
                key = key[len(prefix):]
                if selected is None:
                    found[solver][key] = None
                elif key in selected:
                    wall = float(run["rtime"])
                    status = run["sat_result"] if run["status"] and run["sat_result"] in VALID else run["result"]
                    if wall < 0:
                        if status in VALID:
                            raise ValueError(f"negative solved time: {key}")
                        wall = limit  # upstream sentinel with no elapsed measurement
                    found[solver][key] = (status, wall)
    else:
        with gzip.open(download(cache, *COMP), "rb") as src:
            for row in ijson.items(src, "results.item", use_float=True):
                f, solver = row["file"], row["solver"]
                if row["track"] != "SingleQuery" or f["incremental"] or f["logic"] != "QF_NIA" or solver not in solvers:
                    continue
                key = "/".join([*f["family"], f["name"]])
                if selected is not None and key not in selected:
                    continue
                if key in found[solver]:
                    raise ValueError(f"duplicate: {key}/{solver}")
                found[solver][key] = None if selected is None else (row["result"], row["wallclock_time"])
    if selected is not None:
        for solver in solvers:
            if set(found[solver]) != selected:
                raise ValueError(f"incomplete requested records: {solver}")
        for key in selected:
            values = [found[s][key] for s in solvers]
            if any(t < 0 or not math.isfinite(t) for _, t in values):
                raise ValueError(f"invalid time: {key}")
            if {s for s, _ in values} >= VALID:
                raise ValueError(f"contradictory SAT/UNSAT answers: {key}")
    return found


def label_fields(solvers):
    return [f"{s}_{f}" for s in solvers for f in ("result", "wall_s")]


def labels(key, runs):
    return {f"{s}_{f}": v for s, rows in runs.items()
            for f, v in zip(("result", "wall_s"), rows[key])}


def formula_table(cache, keys, workers):
    dest = cache / "extracted"
    archive = download(cache, *FORMULA)
    unpack_selected(archive, dest, keys)
    order = sorted(keys)
    with ProcessPoolExecutor(workers) as pool:
        for i, (key, (values, sha, elapsed)) in enumerate(
                zip(order, pool.map(timed_features, (dest / k for k in order), chunksize=3)), 1):
            if i % 2000 == 0:
                print(f"Extracted {i}/{len(keys)} formulas", flush=True)
            yield dict(instance=key, family=key.split("/")[0], formula_sha256=sha,
                       structure_sha256=fingerprint(values), feature_s=round(elapsed, 6), **values)


def prepare(cache, output, workers):
    output.mkdir(parents=True, exist_ok=True)
    old, held = history()
    memberships, accounting = {}, {}
    for source in SOURCES:
        entries = records(source, cache)
        sets = [set(rows) for rows in entries.values()]
        memberships[source] = set.intersection(*sets)
        accounting[source] = dict(per_solver={s: len(x) for s, x in entries.items()},
                                  complete=len(memberships[source]), incomplete=len(set.union(*sets) - memberships[source]))
    all_keys = set.union(*memberships.values())
    eligible_paths = {k for k in all_keys
                      if k not in (old if k.split("/")[0] in TEST_FAMILIES else held).sets[0]}
    formulas = list(formula_table(cache, eligible_paths, workers))
    pools = {}
    dev_candidates = Identities()
    for split in ("development", "test"):
        seen = Identities()
        accepted = []
        exclusions = Counter()
        reference = held if split == "development" else old
        for r in formulas:  # sorted by path, representative chosen without outcomes
            if (r["family"] in TEST_FAMILIES) != (split == "test"):
                continue
            if reference.matches(r):
                exclusions["historical_hash_or_structure"] += 1
                continue
            if split == "development":
                dev_candidates.add(r)
            elif dev_candidates.matches(r):
                exclusions["held_against_development"] += 1
                continue
            if seen.matches(r):
                exclusions["within_partition"] += 1
                continue
            accepted.append(r)
            seen.add(r)
        pools[split] = accepted
        accounting[split] = dict(accepted=len(accepted), exclusions=exclusions)
    for source, (_, solvers) in SOURCES.items():
        dest = output / source
        rows = [r for r in pools["development"] if r["instance"] in memberships[source]]
        test = [r for r in pools["test"] if r["instance"] in memberships[source]]
        runs = records(source, cache, {r["instance"] for r in rows})
        groups = [r["family"] for r in rows]
        folds = np.zeros(len(rows), int)
        for fold, (_, val) in enumerate(GroupKFold(4).split(folds, groups=groups)):
            folds[val] = fold
        with writer(dest / "development.csv.gz", [*META, "fold", *label_fields(solvers)]) as out:
            for row, fold in zip(rows, folds):
                out.writerow(dict(row, fold=fold, **labels(row["instance"], runs)))
        with writer(dest / "test_features.csv.gz", META) as out:
            out.writerows(test)
        accounting[source].update(development_families=Counter(groups), test_families=Counter(r["family"] for r in test))
    accounting.update(complete_in_either_source=len(all_keys), excluded_by_historical_path=len(all_keys - eligible_paths),
                      old_paths=len(old.sets[0]), old_test_paths=len(held.sets[0]))
    put_json(output / "split.json", accounting)
    print(json.dumps(accounting, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True, help="contains logs/nia from the CAV archive")
    p.add_argument("--output", type=Path, default=ROOT)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    prepare(args.cache, args.output, args.workers)
