"""Compute label-free normalized inputs for both the archived studies and the new family."""

import argparse
import hashlib
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import chain
from pathlib import Path
from time import perf_counter

from smtselect.study.data import (
    ROOT as PREVIOUS,
    SOURCES as OLD_SOURCES,
    fingerprint,
    history,
    put_json,
    read_table,
    writer,
)
from .local import ROOT, development_keys
from .preprocess import FEATURE_COLUMNS, normalize, prepare

META = ("instance", "family", "formula_sha256", "structure_sha256", "normalized_sha256", "feature_s")
FIELDS = (*META, *FEATURE_COLUMNS)


def get_row(args):
    key, path, dest = args
    obj = prepare(path)
    if dest is not None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(obj.normalized)
    return dict(
        instance=key,
        family=key.split("/")[0],
        formula_sha256=obj.raw_sha,
        structure_sha256=fingerprint(obj.values),
        normalized_sha256=obj.normalized_sha,
        feature_s=round(obj.elapsed, 7),
        **obj.values,
    )


def old_tables():
    tables = {}
    for part, filename in (("development", "development.csv.gz"), ("test", "test_features.csv.gz")):
        merged = {}
        for source in OLD_SOURCES:
            merged.update({r["instance"]: r for r in read_table(PREVIOUS / source / filename)})
        tables[part] = merged
    return tables


def build(stage, cache, originals, workers):
    cache.mkdir(parents=True, exist_ok=True)
    old = old_tables()
    sample = set(development_keys())
    if stage == "local-dev":
        tasks = [(k, originals / k, cache / "normalized" / k) for k in sorted(sample)]
    elif stage == "archive":
        keys = sorted(set.union(*(set(v) for v in old.values())) - sample)
        tasks = [(k, originals / k, None) for k in keys]
    else:
        keys = [r["instance"] for r in read_table(cache / "snapshots.csv.gz")]
        tasks = [(k, cache / "snapshots" / k, cache / "normalized" / k) for k in keys]
    tmp = cache / f"{stage}.tmp.csv.gz"
    with ProcessPoolExecutor(workers) as pool, writer(tmp, FIELDS) as out:
        for i, row in enumerate(pool.map(get_row, tasks, chunksize=2), 1):
            if stage != "fresh":
                ref = old["development"].get(row["instance"]) or old["test"][row["instance"]]
                if (
                    row["formula_sha256"] != ref["formula_sha256"]
                    or row["structure_sha256"] != ref["structure_sha256"]
                ):
                    raise ValueError(f"different source formula: {row['instance']}")
            out.writerow(row)
            if i % 1000 == 0:
                print(stage, i, len(tasks), flush=True)
    tmp.replace(cache / f"{stage}.csv.gz")
    print(stage, len(tasks), flush=True)


def combine(cache):
    old = old_tables()
    archived = {
        r["instance"]: r for name in ("archive", "local-dev") for r in read_table(cache / f"{name}.csv.gz")
    }
    if set(archived) != set(old["development"]) | set(old["test"]):
        raise ValueError("archive coverage differs from stored manifests")
    hist, _ = history()
    known_norm = set()
    for row in archived.values():
        hist.add(row)
        known_norm.add(row["normalized_sha256"])
    candidates = read_table(cache / "fresh.csv.gz")
    fresh, excluded = [], Counter()
    for r in candidates:
        if hist.matches(r):
            excluded["path_formula_or_structure"] += 1
        elif r["normalized_sha256"] in known_norm:
            excluded["normalized"] += 1
        else:
            fresh.append(r)
        hist.add(r)
        known_norm.add(r["normalized_sha256"])
    with writer(ROOT / "local/test_features.csv.gz", FIELDS) as out:
        out.writerows(fresh)
    held_norm = {archived[k]["normalized_sha256"] for k in old["test"]} | {
        r["normalized_sha256"] for r in fresh
    }
    accepted = {}
    removed = Counter()
    for k in sorted(old["development"]):
        n = archived[k]["normalized_sha256"]
        if n in held_norm:
            removed["shared_with_test"] += 1
        elif n in accepted:
            removed["within_development"] += 1
        else:
            accepted[n] = k
    for part, keys in (("development", sorted(accepted.values())), ("test", sorted(old["test"]))):
        with writer(ROOT / f"{part}_features.csv.gz", FIELDS) as out:
            out.writerows(archived[k] for k in keys)
    provenance = {r["instance"]: r for r in read_table(cache / "snapshots.csv.gz")}
    with writer(ROOT / "local/upstream.csv.gz", ["instance", "git_blob", "snapshot_file_sha256"]) as out:
        out.writerows(provenance[k] for k in sorted(provenance))
    put_json(
        ROOT / "isolation.json",
        dict(
            development_before=len(old["development"]),
            development_after=len(accepted),
            development_exclusions=removed,
            historical_test_formulas=len(old["test"]),
            fresh_input_files=len(candidates),
            fresh_retained=len(fresh),
            fresh_exclusions=excluded,
            family_overlap=sorted(
                {archived[k]["family"] for k in accepted.values()}
                & {r["family"] for r in chain(old["test"].values(), fresh)}
            ),
            normalized_overlap=len(held_norm & set(accepted)),
        ),
    )


def time_normalization(task):
    key, raw, expected = task
    start = perf_counter()
    normalized = normalize(raw.read_bytes())
    finished = perf_counter()
    with tempfile.NamedTemporaryFile(suffix=".smt2") as tmp:
        tmp.write(normalized)
        tmp.flush()
        staged = perf_counter()
    sha = hashlib.sha256(normalized).hexdigest()
    if sha != expected:
        raise ValueError(f"non-reproducible canonical input: {key}")
    return dict(
        instance=key, normalized_sha256=sha, normalization_s=finished - start, stage_s=staged - finished
    )


def normalization_baseline(cache, workers):
    rows = read_table(ROOT / "local/test_features.csv.gz")
    tasks = [(r["instance"], cache / "snapshots" / r["instance"], r["normalized_sha256"]) for r in rows]
    with (
        ProcessPoolExecutor(workers) as pool,
        writer(
            ROOT / "local/normalization.csv.gz",
            ["instance", "normalized_sha256", "normalization_s", "stage_s"],
        ) as out,
    ):
        out.writerows(pool.map(time_normalization, tasks, chunksize=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("local-dev", "archive", "fresh", "combine", "normalization"))
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--formulas", type=Path)
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    if a.stage == "combine":
        combine(a.cache)
    elif a.stage == "normalization":
        normalization_baseline(a.cache, a.workers)
    else:
        build(a.stage, a.cache, a.formulas, a.workers)
