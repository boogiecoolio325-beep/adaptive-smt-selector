"""Reconstruct the competition input order and encode relative operator positions."""

import argparse
import hashlib
import re
import resource
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from smtselect.data import DATASET, DATASET_2026, digest
from smtselect.features import FEATURES, extract_bytes, formula_input
from smtselect.study.data import read_table, put_json, writer
from .features import ROOT, OPS, HEAD
from .official_model import transform

DIR = ROOT / "scrambled"
SEEDS = {2025: 757067271, 2026: 22731074}
INDEX = {o.encode(): j for j, o in enumerate(OPS)}
POSITIONS = tuple(f"position{p}_{o}" for p in range(4) for o in OPS)


def features(raw):
    baseline, sha = extract_bytes(raw)
    clean, _ = formula_input(raw)
    heads = HEAD.findall(re.sub(rb"\|[^|]*\|", b"_", clean))
    order = [INDEX[q] for q in heads if q in INDEX]
    pos = np.minimum(3, 4 * np.arange(len(order)) // max(1, len(order)))
    codes = pos * len(OPS) + np.asarray(order, dtype=int)
    counts = np.bincount(codes, minlength=len(POSITIONS))
    return np.array([baseline[n] for n in FEATURES]), counts, sha


def design(raw, counts):
    counts = np.asarray(counts).reshape(-1, 4, len(OPS))
    freq = counts / np.maximum(1, counts.sum(axis=2, keepdims=True))
    return np.column_stack(
        (transform(raw), np.log1p(counts).reshape(len(raw), -1), freq.reshape(len(raw), -1))
    )


def one(task):
    year, row, root, binpath, cache = task
    k = row["instance"]
    original = (root / k).read_bytes()
    executable, _ = formula_input(original)
    if hashlib.sha256(executable).hexdigest() != row["formula_sha256"]:
        raise ValueError("source digest mismatch: " + k)
    args = [str(binpath), "-term_annot", "pattern", "-seed", str(SEEDS[year])]
    run = subprocess.run(args, input=original, capture_output=True)
    method = "competition_command"
    if run.returncode and b"Encountered non-SMT-COMP command" in run.stderr:
        # The public source edition contains optional commands on a few formulas.
        # Retain the entire test population and mark these reconstructions separately.
        method = "without_auxiliary_commands"
        run = subprocess.run(
            args, input=b"(set-logic QF_NIA)\n" + executable + b"\n(check-sat)\n", capture_output=True
        )
    if run.returncode:
        raise ValueError(f"scrambler error for {k}: {run.stderr[:250]!r}")
    data = run.stdout
    dst = cache / str(year) / k
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(data)
    start = perf_counter()
    basic, pos, sha = features(data)
    elapsed = perf_counter() - start
    return dict(
        instance=k,
        source_sha256=row["formula_sha256"],
        scrambled_sha256=sha,
        reconstruction=method,
        feature_s=elapsed,
        **dict(zip(FEATURES, basic)),
        **dict(zip(POSITIONS, pos)),
    )


def build(root, binary, cache, workers):
    # The official scrambler recursively prints nested terms and requests a 1 GiB stack.
    soft, hard = resource.getrlimit(resource.RLIMIT_STACK)
    limit = 1 << 30
    if hard != resource.RLIM_INFINITY:
        limit = min(limit, hard)
    if soft != resource.RLIM_INFINITY and soft < limit:
        resource.setrlimit(resource.RLIMIT_STACK, (limit, hard))
    for year, source in ((2025, DATASET), (2026, DATASET_2026)):
        items = read_table(source)
        with (
            ProcessPoolExecutor(workers) as pool,
            writer(
                DIR / f"features_{year}.csv.gz",
                [
                    "instance",
                    "source_sha256",
                    "scrambled_sha256",
                    "reconstruction",
                    "feature_s",
                    *FEATURES,
                    *POSITIONS,
                ],
            ) as out,
        ):
            for i, r in enumerate(
                pool.map(one, ((year, row, root, binary, cache) for row in items), chunksize=3), 1
            ):
                out.writerow(r)
                if i % 3000 == 0:
                    print(year, i, len(items), flush=True)
        print(year, len(items), flush=True)
    put_json(
        DIR / "reconstruction.json",
        dict(
            seeds=SEEDS,
            binary_sha256=digest(binary),
            options=["-term_annot", "pattern", "-seed", "YEAR_SEED"],
            scrambler_revision="2f2dbcd69d98894031c6359add0a898cd071bd98",
            config_revision="6e327cced1289e0925bb444de23ebc24f45db6a0",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--formulas", type=Path, required=True)
    p.add_argument("--scrambler", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--workers", type=int, default=24)
    a = p.parse_args()
    build(a.formulas, a.scrambler, a.cache, a.workers)
