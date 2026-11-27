"""Integer-variable co-occurrence and connectivity in arithmetic atoms before solving."""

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
from .motifs import WIDTH
from .rewrite import compiled_library
from .single_features import DIR

NAMES = (
    "variables",
    "atoms",
    "complete_atoms",
    "truncated_atoms",
    "products",
    "repeated_factor_products",
    "equalities",
    "linear_equalities",
    "nonlinear_atoms",
    "one_var_atoms",
    "two_var_atoms",
    "wide_atoms",
    "mean_atom_width",
    "p90_atom_width",
    "max_atom_width",
    "mean_nonlinear_width",
    "active_variables",
    "nonlinear_variables",
    "linear_nonlinear_bridge_variables",
    "incidence_edges",
    "mean_variable_degree",
    "p90_variable_degree",
    "max_variable_degree",
    "max_nonlinear_degree",
    "components",
    "largest_component",
    "nonlinear_components",
    "largest_nonlinear_component",
    "cycle_rank",
)
POS = {name: i for i, name in enumerate(NAMES)}


@lru_cache(maxsize=1)
def function():
    lib = compiled_library(Path(__file__).with_suffix(".cpp"))
    fn = lib.incidence_stats
    fn.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_double)]
    fn.restype = ctypes.c_char_p
    return fn


def features(raw):
    clean, _ = formula_input(raw)
    values = np.empty(len(NAMES), np.float64)
    err = function()(b"(set-logic QF_NIA)\n" + clean, values.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
    if err:
        raise ValueError(err.decode())
    return values, hashlib.sha256(clean).hexdigest()


def augment(z, values):
    ratios = [
        ("truncated_atoms", "atoms"),
        ("nonlinear_atoms", "complete_atoms"),
        ("repeated_factor_products", "products"),
        ("linear_nonlinear_bridge_variables", "active_variables"),
        ("largest_component", "active_variables"),
        ("largest_nonlinear_component", "nonlinear_variables"),
        ("incidence_edges", "complete_atoms"),
        ("cycle_rank", "incidence_edges"),
        ("max_variable_degree", "active_variables"),
    ]
    cols = [values[:, POS[n]] / np.maximum(1, values[:, POS[d]]) for n, d in ratios]
    return np.column_stack((z[:, : -2 * WIDTH], np.log1p(values), *cols, z[:, -2 * WIDTH :])).astype(
        np.float32
    )


def one(task):
    key, sha, p = task
    started = perf_counter()
    values, actual = features(p.read_bytes())
    cost = perf_counter() - started
    if actual != sha:
        raise ValueError("unexpected original input: " + key)
    return dict(instance=key, formula_sha256=sha, feature_s=cost, **dict(zip(NAMES, values)))


def build(cav, current, workers):
    inputs = {}
    for source, root in (("cav", cav), ("matched", current), ("later", current)):
        for r in read_table(DIR / (source + ".csv.gz")):
            k, sha = r["instance"], r["formula_sha256"]
            inputs.setdefault((k, sha), (k, sha, root / k))
    function()
    with (
        ProcessPoolExecutor(workers) as pool,
        writer(DIR / "incidence.csv.gz", ["instance", "formula_sha256", "feature_s", *NAMES]) as out,
    ):
        for i, r in enumerate(pool.map(one, inputs.values(), chunksize=4), 1):
            out.writerow(r)
            if i % 4000 == 0:
                print(i, len(inputs), flush=True)
    print("complete", len(inputs), flush=True)


def add_sample(sample, lookup):
    rows = [lookup[r["instance"], r["formula_sha256"]] for r in sample.rows]
    values = np.array([[float(r[n]) for n in NAMES] for r in rows])
    sample.z = augment(sample.z, values)
    sample.cost += np.array([float(r["feature_s"]) for r in rows])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cav", type=Path, required=True)
    p.add_argument("--current", type=Path, required=True)
    p.add_argument("--workers", type=int, default=18)
    a = p.parse_args()
    build(a.cav, a.current, a.workers)
