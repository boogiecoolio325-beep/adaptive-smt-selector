"""Shared sparse structural context features for single-query QF_NIA selection."""

import argparse
import ctypes
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import islice
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import sparse

from smtselect.features import formula_input
from smtselect.study.data import read_table, writer
from .rewrite import compiled_library
from .single_features import DIR as SINGLE
from .transfer_data import DIR

BINS = 2048
WIDTH = 5 * BINS


@lru_cache(maxsize=1)
def function():
    fun = compiled_library(Path(__file__).with_suffix(".cpp")).count_context_graph
    fun.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint32)]
    fun.restype = ctypes.c_char_p
    return fun


def extract(raw):
    formula, _ = formula_input(raw)
    counts = np.empty(WIDTH, np.uint32)
    error = function()(b"(set-logic QF_NIA)\n" + formula,
                       counts.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)))
    if error:
        raise ValueError(error.decode())
    return counts, hashlib.sha256(formula).hexdigest()


def feature_record(task):
    expected, path = task
    start = perf_counter()
    counts, actual = extract(path.read_bytes())
    seconds = perf_counter() - start
    if actual != expected:
        raise ValueError(f"wrong graph input {path}")
    indices = counts.nonzero()[0].astype(np.int32)
    return actual, seconds, indices, counts[indices]


def build(section, sources, workers):
    directory = DIR / "context" / section
    directory.mkdir(parents=True, exist_ok=True)
    inputs = {}
    for table, root in sources:
        for row in read_table(table):
            inputs.setdefault(row["formula_sha256"], root / row["instance"])
    function()
    with (ProcessPoolExecutor(workers) as pool,
          writer(directory / "index.csv.gz", ["formula_sha256", "feature_s", "graph_sha256"]) as out):
        records = pool.map(feature_record, sorted(inputs.items()), chunksize=4)
        n = 0
        while batch := list(islice(records, 1024)):
            ix = np.concatenate([r[2] for r in batch])
            values = np.concatenate([r[3] for r in batch])
            offsets = np.cumsum([0, *(len(r[2]) for r in batch)])
            part = sparse.csr_matrix((values, ix, offsets), shape=(len(batch), WIDTH))
            sparse.save_npz(directory / f"{n:05d}.npz", part)
            for sha, seconds, cols, vals in batch:
                fingerprint = hashlib.sha256(cols.astype("<i4").tobytes() + vals.astype("<u4").tobytes())
                out.writerow(dict(formula_sha256=sha, feature_s=seconds, graph_sha256=fingerprint.hexdigest()))
            n += len(batch)
            print(section, n, "/", len(inputs), flush=True)


def read(section):
    directory = DIR / "context" / section
    records = read_table(directory / "index.csv.gz")
    parts = [sparse.load_npz(directory / f"{i:05d}.npz") for i in range(0, len(records), 1024)]
    counts = sparse.vstack(parts, format="csr")
    if counts.shape != (len(records), WIDTH):
        raise ValueError("incomplete graph table")
    for i, row in enumerate(records):
        start, end = counts.indptr[i:i + 2]
        cols = counts.indices[start:end].astype("<i4")
        vals = counts.data[start:end].astype("<u4")
        if row["graph_sha256"] != hashlib.sha256(cols.tobytes() + vals.tobytes()).hexdigest():
            raise ValueError("misaligned graph table")
    return records, counts


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("section", choices=("archive", "sessions"))
    p.add_argument("--cav", type=Path)
    p.add_argument("--matched", type=Path)
    p.add_argument("--later", type=Path)
    p.add_argument("--sessions", type=Path)
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    if a.section == "archive":
        inputs = [(SINGLE / (n + ".csv.gz"), path)
                  for n, path in (("cav", a.cav), ("matched", a.matched), ("later", a.later))]
    else:
        inputs = [(DIR / "sessions_features.csv.gz", a.sessions)]
    build(a.section, inputs, a.workers)
