"""Measure anonymous expression neighborhoods without executing a candidate solver."""

import argparse
import ctypes
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np

from smtselect.features import formula_input
from smtselect.study.data import read_table, writer
from .data import FAST
from .features import ROOT
from .rewrite import compiled_library
from .temporal import SIGNATURES

DIR = ROOT / "motifs"
WIDTH = 512


@lru_cache(maxsize=1)
def count_function():
    lib = compiled_library(Path(__file__).with_suffix(".cpp"))
    fun = lib.count_motifs
    fun.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint32)]
    fun.restype = ctypes.c_char_p
    return fun


def extract(raw):
    formula, _ = formula_input(raw)
    values = np.empty(WIDTH, np.uint32)
    error = count_function()(
        b"(set-logic QF_NIA)\n" + formula, values.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))
    )
    if error:
        raise ValueError(error.decode())
    return values, hashlib.sha256(formula).hexdigest()


def one(task):
    key, expected, path = task
    start = perf_counter()
    counts, sha = extract(path.read_bytes())
    elapsed = perf_counter() - start
    if sha != expected:
        raise ValueError("source formula mismatch: " + key)
    signature = hashlib.sha256(counts.astype("<u4", copy=False).tobytes()).hexdigest()
    return dict(instance=key, formula_sha256=sha, motif_sha256=signature, feature_s=elapsed), counts


def build(current, earlier, workers):
    items = {}
    for table, root in [
        (SIGNATURES, current),
        (FAST / "development_features.csv.gz", earlier),
        (FAST / "test_features.csv.gz", earlier),
    ]:
        for row in read_table(table):
            key, sha = row["instance"], row["formula_sha256"]
            # Some earlier releases reuse a path for a different formula. Keep the
            # contemporary bytes; the training join separately verifies each label's digest.
            items.setdefault(key, (key, sha, root / key))
    count_function()
    keys = sorted(items)
    counts = np.empty((len(keys), WIDTH), np.uint32)
    manifest = []
    with ProcessPoolExecutor(workers) as pool:
        for i, (row, x) in enumerate(pool.map(one, (items[k] for k in keys), chunksize=4)):
            counts[i] = x
            manifest.append(row)
            if (i + 1) % 5000 == 0:
                print(i + 1, len(keys), flush=True)
    with writer(DIR / "manifest.csv.gz", list(manifest[0])) as out:
        out.writerows(manifest)
    np.savez_compressed(DIR / "counts.npz", counts=counts)
    print(len(keys), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--current", type=Path, required=True)
    p.add_argument("--earlier", type=Path, required=True)
    p.add_argument("--workers", type=int, default=32)
    a = p.parse_args()
    build(a.current, a.earlier, a.workers)
