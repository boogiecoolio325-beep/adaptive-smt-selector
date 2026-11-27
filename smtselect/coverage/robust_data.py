"""Prepare a family-disjoint, content-disjoint blind panel and compare to prior cohorts."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import tempfile
from time import perf_counter

from smtselect.data import DATASET, DATASET_2026, digest
from smtselect.fastest.preprocess import normalize
from smtselect.study.data import fingerprint, put_json, read_table, writer
from .algebra_data import DIR as ALG, IDENTITY, time_batch
from .data import FAST
from .features import ROOT
from .rewrite import prepare
from .rewrite_data import COLUMNS, hash_order
from .temporal import SIGNATURES

DIR = ROOT / "robust"


def fresh(rows, old, earlier, current):
    blocked = [{r[c] for r in [*rows, *old]} for c in IDENTITY]
    dev_families = {r["family"] for r in rows}
    for path in (FAST / "panel/test_features.csv.gz", FAST / "local/test_features.csv.gz"):
        for r in read_table(path):
            for s, c in zip(blocked, ("instance", "formula_sha256", "structure_sha256", "normalized_sha256")):
                s.add(r[c])
    records = {}
    for r in read_table(FAST / "test_features.csv.gz"):
        records[r["instance"]] = (
            dict(
                instance=r["instance"],
                family=r["family"],
                formula_sha256=r["formula_sha256"],
                structure_sha256=r["structure_sha256"],
                base_sha256=r["normalized_sha256"],
            ),
            earlier,
        )
    norm = {r["instance"]: r["normalized_sha256"] for r in read_table(SIGNATURES)}
    for path in (DATASET, DATASET_2026):
        for r in read_table(path):
            if r["family"] not in dev_families:
                records[r["instance"]] = (
                    dict(
                        instance=r["instance"],
                        family=r["family"],
                        formula_sha256=r["formula_sha256"],
                        structure_sha256=fingerprint(r),
                        base_sha256=norm[r["instance"]],
                    ),
                    current,
                )
    result = []
    counts = Counter()
    for k in sorted(records, key=hash_order):
        r, root = records[k]
        family = r["family"]
        if (
            family in dev_families
            or counts[family] >= 384
            or any(r[c] in s for c, s in zip(IDENTITY, blocked))
        ):
            continue
        for s, c in zip(blocked, IDENTITY):
            s.add(r[c])
        result.append((r, root))
        counts[family] += 1
    return result


def single(task):
    r, root, cache = task
    k = r["instance"]
    start = perf_counter()
    raw = (root / k).read_bytes()
    _, z, sha = prepare(raw)
    prep = perf_counter() - start
    start = perf_counter()
    base = normalize(raw)
    with tempfile.NamedTemporaryFile(suffix=".smt2") as f:
        f.write(base)
        f.flush()
    norm = perf_counter() - start
    if sha != r["formula_sha256"] or hashlib.sha256(base).hexdigest() != r["base_sha256"]:
        raise ValueError("changed benchmark " + k)
    for rep, content in (("raw", raw), ("base", base)):
        p = cache / rep / k
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content)
    return dict(
        **{c: r[c] for c in IDENTITY},
        family=r["family"],
        preparation_s=prep,
        base_preparation_s=norm,
        **dict(zip(COLUMNS, z)),
    )


def build(earlier, current, cache, workers):
    dev, old = (read_table(ALG / f"{s}_features.csv.gz") for s in ("development", "test"))
    supplements = fresh(dev, old, earlier, current)
    with ProcessPoolExecutor(workers) as pool:
        held = list(pool.map(single, [(r, root, cache) for r, root in supplements], chunksize=3))
    with writer(DIR / "new_features.csv.gz", list(held[0])) as out:
        out.writerows(held)
    put_json(
        DIR / "isolation.json",
        dict(
            development=len(dev),
            previous=len(old),
            new=len(held),
            new_families=dict(Counter(r["family"] for r in held)),
        ),
    )
    print(len(held), flush=True)


def timings(cache, bins, workers):
    d = DIR / "robust_local"
    check(d)
    rows = read_table(DIR / "new_features.csv.gz")
    for r in rows:
        if digest(cache / "base" / r["instance"]) != r["base_sha256"]:
            raise ValueError("changed reference formula")
    d.mkdir(parents=True, exist_ok=True)
    # The same measurement helper as the two earlier local panels. Only new IDs require jobs.
    time_batch(rows, "base", "test", cache, bins, workers, [], d)
    put_json(
        d / "test_machines.json",
        {p.name: json.loads(p.read_text()) for p in sorted((cache / "trials").glob("test-*_machine.json"))},
    )


def check(d):
    for f, h in json.loads((d / "freeze.json").read_text()).items():
        if digest(d / f) != h:
            raise ValueError("freeze mismatch: " + f)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "test"))
    p.add_argument("--earlier", type=Path)
    p.add_argument("--current", type=Path)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--bins", nargs=3)
    p.add_argument("--workers", type=int, default=64)
    a = p.parse_args()
    if a.stage == "prepare":
        build(a.earlier, a.current, a.cache, a.workers)
    else:
        timings(a.cache, a.bins, a.workers)
