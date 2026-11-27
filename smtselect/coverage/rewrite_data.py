"""Create separated cohorts and collect both input representations without reading test answers in training."""

import argparse
import hashlib
import json
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

from smtselect.data import digest
from smtselect.fastest.local import measure
from smtselect.fastest.panel import PANEL, capped
from smtselect.fastest.preprocess import normalize
from smtselect.study.data import read_table, put_json, writer
from .data import FAST
from .features import ROOT, NAMES as SURFACE
from .rewrite import NAMES as THEORY, prepare, library

DIR = ROOT / "rewrite"
COLUMNS = (*SURFACE, *THEORY, "output_bytes")
RUN_KEYS = ("instance", "solver", "repeat", "result", "seconds", "cpu")


def hash_order(k):
    return hashlib.sha256(k.encode()).digest()


def cohorts():
    oldtrain = {r["instance"] for r in read_table(PANEL / "development_features.csv.gz")}
    oldtest = {r["instance"] for r in read_table(PANEL / "test_features.csv.gz")}
    alltrain = read_table(FAST / "development_features.csv.gz")
    extra = set(
        sorted((r["instance"] for r in alltrain if r["instance"] not in oldtrain), key=hash_order)[:768]
    )
    dev = [r for r in alltrain if r["instance"] in oldtrain | extra]
    remaining = [r for r in read_table(FAST / "test_features.csv.gz") if r["instance"] not in oldtest]
    keys = set(capped(remaining, 1024))
    test = [r for r in remaining if r["instance"] in keys]
    for col in ("instance", "family", "formula_sha256", "structure_sha256", "normalized_sha256"):
        if {r[col] for r in dev} & {r[col] for r in test}:
            raise ValueError("shared " + col)
    return {"development": dev, "test": test}


def one(task):
    row, originals, cache = task
    key = row["instance"]
    start = perf_counter()
    raw = (originals / key).read_bytes()
    reduced, z, sha = prepare(raw)
    prepared = perf_counter()
    if sha != row["formula_sha256"]:
        raise ValueError("wrong original formula: " + key)
    with tempfile.NamedTemporaryFile(suffix=".smt2") as tmp:
        stage = perf_counter()
        tmp.write(reduced)
        tmp.flush()
        stage_s = perf_counter() - stage
    base_start = perf_counter()
    canonical = normalize(raw)
    baseline_s = perf_counter() - base_start
    if hashlib.sha256(canonical).hexdigest() != row["normalized_sha256"]:
        raise ValueError("canonical input differs: " + key)
    for rep, data in (("base", canonical), ("reduced", reduced)):
        path = cache / rep / key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return dict(
        instance=key,
        family=row["family"],
        formula_sha256=sha,
        structure_sha256=row["structure_sha256"],
        base_sha256=row["normalized_sha256"],
        reduced_sha256=hashlib.sha256(reduced).hexdigest(),
        feature_s=prepared - start,
        stage_s=stage_s,
        base_preparation_s=baseline_s + stage_s,
        **dict(zip(COLUMNS, z)),
    )


def prepare_data(cache, originals, workers):
    library()
    poolrows = cohorts()
    all_rows = {}
    for side, rows in poolrows.items():
        with ProcessPoolExecutor(workers) as pool:
            output = list(pool.map(one, [(r, originals, cache) for r in rows], chunksize=3))
        all_rows[side] = output
        print(side, len(output), sum(r["linearized_products"] > 0 for r in output), flush=True)
    seen = {r["reduced_sha256"] for r in all_rows["test"]}
    training = []
    for r in all_rows["development"]:
        if r["reduced_sha256"] not in seen:
            training.append(r)
            seen.add(r["reduced_sha256"])
    excluded = len(all_rows["development"]) - len(training)
    all_rows["development"] = training
    put_json(
        DIR / "isolation.json",
        dict(development=len(training), test=len(all_rows["test"]), development_rewrite_collisions=excluded),
    )
    for side, output in all_rows.items():
        with writer(DIR / f"{side}_features.csv.gz", list(output[0])) as w:
            w.writerows(output)


def check_lock():
    for name, sha in json.loads((DIR / "freeze.json").read_text()).items():
        if digest(DIR / name) != sha:
            raise ValueError("rewrite freeze mismatch: " + name)


def timings(side, cache, bins, workers):
    if side == "test":
        check_lock()
    rows = read_table(DIR / f"{side}_features.csv.gz")
    keys = [r["instance"] for r in rows]
    for r in rows:
        for rep in ("base", "reduced"):
            if digest(cache / rep / r["instance"]) != r[rep + "_sha256"]:
                raise ValueError("incorrect solver input")
    reused = {}
    if side == "development":
        reused = {
            k: []
            for k in set(keys) & {r["instance"] for r in read_table(PANEL / "development_features.csv.gz")}
        }
        for r in read_table(PANEL / "development_runs.csv.gz"):
            if r["instance"] in reused:
                reused[r["instance"]].append(r)
    base = {}
    for rep in ("base", "reduced"):
        existing = (
            reused
            if rep == "base"
            else {r["instance"]: base[r["instance"]] for r in rows if r["base_sha256"] == r["reduced_sha256"]}
        )
        complete = dict(existing)
        missing = [k for k in keys if k not in existing]
        for i in range(0, len(missing), 144):
            batch = missing[i : i + 144]
            fingerprint = hashlib.sha256("\n".join(batch).encode()).hexdigest()[:16]
            target = cache / "trials" / f"{side}-{rep}-{fingerprint}.csv.gz"
            if (
                not target.exists()
                or not target.with_name(target.name.split(".")[0] + "_machine.json").exists()
            ):
                measure(batch, cache / rep, target, bins, workers)
            for r in read_table(target):
                complete.setdefault(r["instance"], []).append(r)
            print(side, rep, i + len(batch), "/", len(missing), flush=True)
        if set(complete) != set(keys) or any(len(v) != 9 for v in complete.values()):
            raise ValueError("incomplete timing block")
        with writer(DIR / f"{side}_{rep}_runs.csv.gz", RUN_KEYS) as w:
            for k in keys:
                w.writerows(complete[k])
        if rep == "base":
            base = complete
    provenance = {
        p.name: json.loads(p.read_text()) for p in sorted((cache / "trials").glob(f"{side}-*_machine.json"))
    }
    put_json(DIR / f"{side}_machines.json", provenance)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "development", "test"))
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--formulas", type=Path)
    p.add_argument("--workers", type=int, default=48)
    p.add_argument("--bins", nargs=3)
    a = p.parse_args()
    if a.stage == "prepare":
        prepare_data(a.cache, a.formulas, a.workers)
    else:
        timings(a.stage, a.cache, a.bins, a.workers)
