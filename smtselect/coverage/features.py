"""Cheap, identifier-independent syntactic features of the executable formula."""

import argparse
import hashlib
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from smtselect.features import formula_input
from smtselect.fastest.local import ROOT as FAST
from smtselect.fastest.preprocess import normalize
from smtselect.study.data import read_table, writer

ROOT = Path("studies/coverage")
OPS = (
    "assert",
    "declare-fun",
    "declare-const",
    "define-fun",
    "let",
    "and",
    "or",
    "not",
    "ite",
    "=>",
    "=",
    "distinct",
    "<",
    "<=",
    ">",
    ">=",
    "+",
    "-",
    "*",
    "div",
    "mod",
    "^",
)
HEAD = re.compile(rb"\(\s*(\|[^|]*\||[^()\s]+)")
OPEN_ARG = re.compile(rb"\(\s*(and|or|not|ite|=|<=|>=|<|>|\+|-|\*|div|mod)\s+\(\s*(\|[^|]*\||[^()\s]+)")
PAIRS = (
    ("and", "or"),
    ("or", "and"),
    ("not", "="),
    ("or", "not"),
    ("=", "*"),
    ("=", "+"),
    ("<=", "+"),
    (">=", "+"),
    ("+", "*"),
    ("*", "*"),
    ("*", "+"),
    ("ite", "="),
)
NUM = re.compile(rb"(?<![^()\s])[0-9]+(?=[()\s]|$)")
CONST_PRODUCT = re.compile(rb"\(\s*\*\s+(?:[0-9]+|\(\s*-\s+[0-9]+\s*\))(?=[()\s])")
NAMES = (
    "formula_size",
    "forms",
    "numerals",
    "different_numerals",
    "max_digits",
    "zero_literals",
    "one_literals",
    "scalar_products",
    *("op_" + k for k in OPS),
    *("nested_" + a + "_" + b for a, b in PAIRS),
)


def surface(raw):
    formula, _ = formula_input(raw)
    return surface_formula(formula)


def surface_formula(formula):
    # Mask quoted identifiers before lexical counts; labels, paths and :source are absent.
    masked = re.sub(rb"\|[^|]*\|", b"_", formula)
    counts = Counter(HEAD.findall(masked))
    nested = Counter(OPEN_ARG.findall(masked))
    numbers = NUM.findall(masked)
    values = [
        len(formula),
        sum(counts.values()),
        len(numbers),
        len(set(numbers)),
        max(map(len, numbers), default=0),
        numbers.count(b"0"),
        numbers.count(b"1"),
        len(CONST_PRODUCT.findall(masked)),
        *(counts[op.encode()] for op in OPS),
        *(nested[a.encode(), b.encode()] for a, b in PAIRS),
    ]
    return np.array(values, float), hashlib.sha256(formula).hexdigest()


def one(task):
    key, path, needs_normal, expected = task
    start = perf_counter()
    raw = path.read_bytes()
    z, sha = surface(raw)
    elapsed = perf_counter() - start
    norm_sec = 0.0
    if needs_normal:
        start = perf_counter()
        normalized = normalize(raw)
        norm_sec = perf_counter() - start
        if hashlib.sha256(normalized).hexdigest() != expected["normalized_sha256"]:
            raise ValueError(f"canonical input mismatch: {key}")
    if sha != expected["formula_sha256"]:
        raise ValueError(f"raw input mismatch: {key}")
    return dict(instance=key, surface_s=elapsed, normalization_s=norm_sec, **dict(zip(NAMES, z)))


def build(originals, snapshots, workers):
    local_dev = {r["instance"] for r in read_table(FAST / "local/development.csv.gz")}
    local_dev.update(r["instance"] for r in read_table(FAST / "panel/development_features.csv.gz"))
    for filename, base, normal in (
        ("development", originals, local_dev),
        ("test", originals, set()),
        ("elster", snapshots, set()),
    ):
        file = (
            FAST / "local/test_features.csv.gz"
            if filename == "elster"
            else FAST / f"{filename}_features.csv.gz"
        )
        rows = read_table(file)
        with (
            ProcessPoolExecutor(workers) as pool,
            writer(
                ROOT / f"{filename}_surface.csv.gz", ["instance", "surface_s", "normalization_s", *NAMES]
            ) as w,
        ):
            w.writerows(
                pool.map(
                    one,
                    [(r["instance"], base / r["instance"], r["instance"] in normal, r) for r in rows],
                    chunksize=3,
                )
            )
        print(filename, len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--formulas", type=Path, required=True)
    p.add_argument("--snapshots", type=Path, required=True)
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    build(a.formulas, a.snapshots, a.workers)
