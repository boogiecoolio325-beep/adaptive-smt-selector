"""Prepare a fixed old panel and a newly sealed supplement; time development before fitting."""

import argparse
import hashlib
import json
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

from smtselect.data import DATASET, DATASET_2026, digest
from smtselect.fastest.local import measure
from smtselect.fastest.preprocess import normalize
from smtselect.study.data import fingerprint, read_table, put_json, writer
from .data import FAST
from .features import ROOT, NAMES as SURFACE
from .rewrite_data import DIR as PREVIOUS, COLUMNS as ORIGINAL, RUN_KEYS, hash_order
from .temporal import SIGNATURES
from .algebra import prepare

DIR = ROOT / "algebra"
COLUMNS = (*ORIGINAL, *("eliminated_" + n for n in SURFACE))
IDENTITY = ("instance", "formula_sha256", "structure_sha256", "base_sha256")


def prepare_one(task):
    side, row, root, cache = task
    k = row["instance"]
    start = perf_counter()
    raw = (root / k).read_bytes()
    out, vector, sha = prepare(raw)
    elapsed = perf_counter() - start
    if sha != row["formula_sha256"]:
        raise ValueError("incorrect source: " + k)
    start = perf_counter()
    base = normalize(raw)
    base_s = perf_counter() - start
    if hashlib.sha256(base).hexdigest() != row["base_sha256"]:
        raise ValueError("incorrect base representation: " + k)
    with tempfile.NamedTemporaryFile(suffix=".smt2") as f:
        start = perf_counter()
        f.write(out)
        f.flush()
        stage = perf_counter() - start
    for rep, bytes_ in (("raw", raw), ("base", base), ("eliminated", out)):
        path = cache / rep / k
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(bytes_)
    return dict(
        population=side,
        **{c: row[c] for c in IDENTITY},
        family=k.split("/")[0],
        eliminated_sha256=hashlib.sha256(out).hexdigest(),
        feature_s=elapsed,
        stage_s=stage,
        base_preparation_s=base_s + stage,
        **dict(zip(COLUMNS, vector)),
    )


def prepare_data(earlier, current, cache, workers):
    dev, prior = (read_table(PREVIOUS / (s + "_features.csv.gz")) for s in ("development", "test"))
    forbidden = [{r[c] for r in [*dev, *prior]} for c in IDENTITY]
    families = {r["family"] for r in dev}
    for path in (FAST / "panel/test_features.csv.gz", FAST / "local/test_features.csv.gz"):
        for row in read_table(path):
            for seen, c in zip(
                forbidden, ("instance", "formula_sha256", "structure_sha256", "normalized_sha256")
            ):
                seen.add(row[c])
    canonical = {r["instance"]: r["normalized_sha256"] for r in read_table(SIGNATURES)}
    entries = {}
    for table in (DATASET, DATASET_2026):
        for r in read_table(table):
            k = r["instance"]
            if r["family"] not in families:
                entries[k] = dict(
                    instance=k,
                    formula_sha256=r["formula_sha256"],
                    structure_sha256=fingerprint(r),
                    base_sha256=canonical[k],
                )
    extra = []
    per = Counter()
    for k in sorted(entries, key=hash_order):
        row = entries[k]
        family = k.split("/")[0]
        if per[family] >= 512 or any(row[c] in seen for c, seen in zip(IDENTITY, forbidden)):
            continue
        for c, seen in zip(IDENTITY, forbidden):
            seen.add(row[c])
        per[family] += 1
        extra.append(row)
    batches = {}
    for side, items, root in (
        ("development", dev, earlier),
        ("previous", prior, earlier),
        ("supplement", extra, current),
    ):
        with ProcessPoolExecutor(workers) as pool:
            batches[side] = list(pool.map(prepare_one, [(side, r, root, cache) for r in items], chunksize=2))
        print(side, len(items), flush=True)
    # Preserve every pre-existing test question. Remove newly introduced collisions from training.
    eliminated = {r["eliminated_sha256"] for r in batches["previous"]}
    cuts = Counter()
    kept = {}
    for side in ("development", "supplement"):
        kept[side] = []
        for r in batches[side]:
            n = r["eliminated_sha256"]
            if n in eliminated:
                cuts[side] += 1
                continue
            kept[side].append(r)
            eliminated.add(n)
    for side, rows in (
        ("development", kept["development"]),
        ("test", batches["previous"] + kept["supplement"]),
    ):
        with writer(DIR / (side + "_features.csv.gz"), list(rows[0])) as out:
            out.writerows(rows)
    put_json(
        DIR / "isolation.json",
        dict(
            original=len(prior),
            development=len(kept["development"]),
            supplement=len(kept["supplement"]),
            elimination_collisions=dict(cuts),
            supplement_families=dict(Counter(r["family"] for r in kept["supplement"])),
        ),
    )


def time_batch(rows, rep, side, cache, bins, workers, existing, directory=DIR):
    allruns = {r["instance"]: [] for r in rows}
    for run in existing:
        if run["instance"] in allruns:
            allruns[run["instance"]].append(run)
    missing = [k for k, values in allruns.items() if not values]
    for i in range(0, len(missing), 144):
        keys = missing[i : i + 144]
        h = hashlib.sha256("\n".join(keys).encode()).hexdigest()[:16]
        file = cache / "trials" / f"{side}-{rep}-{h}.csv.gz"
        if not file.exists() or not file.with_name(file.name.split(".")[0] + "_machine.json").is_file():
            measure(keys, cache / rep, file, bins, workers)
        for r in read_table(file):
            allruns[r["instance"]].append(r)
        print(side, rep, i + len(keys), "/", len(missing), flush=True)
    if any(len(v) != 9 for v in allruns.values()):
        raise ValueError("incomplete trial set")
    with writer(directory / f"{side}_{rep}_runs.csv.gz", RUN_KEYS) as out:
        for runs in allruns.values():
            out.writerows(runs)


def timings(side, cache, bins, workers):
    rows = read_table(DIR / f"{side}_features.csv.gz")
    rep = "eliminated" if side == "development" else "base"
    for r in rows:
        if digest(cache / rep / r["instance"]) != r[rep + "_sha256"]:
            raise ValueError("cached formula mismatch")
    if side == "test":
        verify_freeze()
        existing = read_table(PREVIOUS / "test_base_runs.csv.gz")
    else:
        existing = read_table(PREVIOUS / "development_base_runs.csv.gz")
        unchanged = {r["instance"] for r in rows if r["base_sha256"] == r["eliminated_sha256"]}
        existing = [r for r in existing if r["instance"] in unchanged]
    time_batch(rows, rep, side, cache, bins, workers, existing)
    put_json(
        DIR / f"{side}_machines.json",
        {
            p.name: json.loads(p.read_text())
            for p in sorted((cache / "trials").glob(side + "-*_machine.json"))
        },
    )


def verify_freeze():
    if any(digest(DIR / f) != h for f, h in json.loads((DIR / "freeze.json").read_text()).items()):
        raise ValueError("algebra freeze mismatch")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "development", "test"))
    p.add_argument("--earlier", type=Path)
    p.add_argument("--current", type=Path)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--bins", nargs=3)
    p.add_argument("--workers", type=int, default=64)
    a = p.parse_args()
    if a.stage == "prepare":
        prepare_data(a.earlier, a.current, a.cache, a.workers)
    else:
        timings(a.stage, a.cache, a.bins, a.workers)
