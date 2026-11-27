"""Earlier-year training cohorts with formula, canonical content and optional program isolation."""

import argparse
import hashlib
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from smtselect.data import DATASET, DATASET_2026
from smtselect.fastest.preprocess import normalize
from smtselect.study.data import read_table, writer
from .features import ROOT
from .rewrite import library, prepare
from .rewrite_data import COLUMNS

SIGNATURES = ROOT / "official/signatures.csv.gz"


def origin(key):
    family, *parts = str(key).split("/")
    name = parts[-1].removesuffix(".smt2")
    if family == "20170427-VeryMax":
        if parts[0] == "SAT14":
            return family + "/SAT14"
        name = re.split(r"__p\d+(?:_|$)|__(?:termination|safety|edge_|invariant)|-obl-\d+", name, 1)[0]
        return family + "/" + name
    if family in (
        "LassoRanker",
        "UltimateLassoRanker",
        "UltimateAutomizer",
        "20230321-UltimateAutomizerSvcomp2023",
    ):
        return family + "/" + re.split(r"_Iteration|\.c(?:\.|_|$)|\.i(?:_|$)", name, 1)[0]
    if family == "20210219-Dartagnan":
        return family + "/" + re.sub(r"-O[0-3s]$", "", name)
    if family == "calypto":
        return family + "/" + name.partition(".cvc")[0]
    if family in ("20220315-MathProblems", "20250331-elster", "20230328-sqrtmodinv-hoenicke"):
        return family + "/" + re.split(r"[_-]?\d", name, 1)[0]
    return family


def signature(task):
    key, sha, path = task
    start = perf_counter()
    raw = path.read_bytes()
    _, v, actual = prepare(raw)
    dt = perf_counter() - start
    if sha != actual:
        raise ValueError("historical formula differs: " + key)
    canonical = hashlib.sha256(normalize(raw)).hexdigest()
    return dict(
        instance=key, formula_sha256=sha, normalized_sha256=canonical, feature_s=dt, **dict(zip(COLUMNS, v))
    )


def build(root, workers):
    keys = {}
    for source in (DATASET, DATASET_2026):
        for r in read_table(source):
            if keys.setdefault(r["instance"], r["formula_sha256"]) != r["formula_sha256"]:
                raise ValueError("different cross-year inputs for one key")
    library()
    with (
        ProcessPoolExecutor(workers) as pool,
        writer(SIGNATURES, ["instance", "formula_sha256", "normalized_sha256", "feature_s", *COLUMNS]) as out,
    ):
        for i, row in enumerate(
            pool.map(signature, [(k, sha, root / k) for k, sha in sorted(keys.items())], chunksize=3), 1
        ):
            out.writerow(row)
            if i % 3000 == 0:
                print(i, len(keys), flush=True)
    print(len(keys), flush=True)


def cohort(old, new, held, programs):
    f = {r["instance"]: r for r in read_table(SIGNATURES)}
    seen = set(new.ids[held])
    hashes = set(new.hashes[held])
    normalized = {f[k]["normalized_sha256"] for k in new.ids[held]}
    structures = {tuple(v) for v in new.x[held, 1:]}
    forbidden = {origin(k) for k in new.ids[held]} if programs else set()
    tr = []
    for i, k in enumerate(old.ids):
        h, n, st = old.hashes[i], f[k]["normalized_sha256"], tuple(old.x[i, 1:])
        if k in seen or h in hashes or n in normalized or st in structures or origin(k) in forbidden:
            continue
        tr.append(i)
        seen.add(k)
        hashes.add(h)
        normalized.add(n)
        structures.add(st)
    return np.array(tr), f


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--formulas", type=Path, required=True)
    p.add_argument("--workers", type=int, default=24)
    a = p.parse_args()
    build(a.formulas, a.workers)
