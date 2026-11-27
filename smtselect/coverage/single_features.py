"""Shared label-free input pipeline for the three single-engine candidates."""

import argparse
import hashlib
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from smtselect.data import digest
from smtselect.fastest.preprocess import normalize
from smtselect.features import FEATURES, extract_bytes
from smtselect.study.data import CAV_HASHES, fingerprint, read_table, writer
from . import algebra, motifs
from .algebra_data import COLUMNS
from .features import ROOT
from .rewrite import library
from .standalone import DIR as NEW

DIR = ROOT / "single"
NAMES = (*FEATURES, *("geometry_" + s for s in COLUMNS))
LOGS = ("z3-no-seq-portfolio", "cvc5", "yices2-new")
HASHES = (
    "4f0084ec389f83baf6df521162af06c83f330f3dac248e430f3cea8167096d93",
    CAV_HASHES["cvc5"],
    CAV_HASHES["yices2-new"],
)
ID_FIELDS = ("instance", "formula_sha256", "normalized_sha256", "structure_sha256", "motif_sha256")


def archive(cache, selected=None):
    """Read membership, or only the explicitly requested rows of each result file."""
    columns = []
    for solver, sha in zip(LOGS, HASHES):
        p = cache / "logs/nia" / (solver + ".json.zst")
        if digest(p) != sha:
            raise ValueError("Unexpected single-engine archive: " + solver)
        log = json.loads(subprocess.check_output(["zstd", "-dc", p]))
        if log["preamble"]["program"] != solver:
            raise ValueError(solver)
        prefix = "smtlib/QF_NIA/"
        if not all(k.startswith(prefix) for k in log["stats"]):
            raise ValueError("Unexpected QF_NIA path")
        if selected is None:
            columns.append({k[len(prefix) :] for k in log["stats"]})
        else:
            columns.append({k: log["stats"][prefix + k] for k in selected})
    return columns


def features(raw):
    basic, sha = extract_bytes(raw)
    _, geometry, other = algebra.prepare(raw)
    counts, graph_sha = motifs.extract(raw)
    if sha != other or sha != graph_sha:
        raise ValueError("Formula identity changed between feature passes")
    return np.r_[[basic[n] for n in FEATURES], geometry], counts, sha


def record(task):
    key, p = task
    started = perf_counter()
    raw = p.read_bytes()
    x, counts, sha = features(raw)
    took = perf_counter() - started
    row = dict(
        instance=key,
        formula_sha256=sha,
        feature_s=took,
        normalized_sha256=hashlib.sha256(normalize(raw)).hexdigest(),
        structure_sha256=fingerprint(dict(zip(FEATURES, x[: len(FEATURES)]))),
        motif_sha256=hashlib.sha256(counts.astype("<u4", copy=False).tobytes()).hexdigest(),
    )
    return dict(row, **dict(zip(NAMES, x))), counts


def checked_counts(source, rows):
    with np.load(DIR / (source + ".npz")) as data:
        counts = data["counts"]
    if counts.shape != (len(rows), motifs.WIDTH):
        raise ValueError("graph histogram dimensions disagree with " + source)
    for r, bucket in zip(rows, counts):
        actual = hashlib.sha256(bucket.astype("<u4", copy=False).tobytes()).hexdigest()
        if r["motif_sha256"] != actual:
            raise ValueError("graph histogram row is misaligned: " + r["instance"])
    return counts


def build(cache, new, workers):
    memberships = archive(cache)
    shared = set.intersection(*memberships)
    print("all logs", [len(s) for s in memberships], "complete", len(shared), flush=True)
    fixed = read_table(NEW / "predictions.csv.gz")
    formula_hashes = {r["instance"]: r["formula_sha256"] for r in fixed}
    library()
    motifs.count_function()
    sources = (
        ("cav", sorted(shared), cache / "formulas/non-incremental/QF_NIA"),
        ("later", sorted(formula_hashes), new),
    )
    with ProcessPoolExecutor(workers) as pool:
        for name, keys, root in sources:
            write_features(pool, name, keys, root, formula_hashes if name == "later" else {})


def write_features(pool, name, keys, root, hashes):
    counts = np.empty((len(keys), motifs.WIDTH), np.uint32)
    with writer(DIR / (name + ".csv.gz"), [*ID_FIELDS, "feature_s", *NAMES]) as out:
        for i, (row, histogram) in enumerate(pool.map(record, ((k, root / k) for k in keys), chunksize=3)):
            if hashes and row["formula_sha256"] != hashes[row["instance"]]:
                raise ValueError("Input digest differs from frozen manifest")
            out.writerow(row)
            counts[i] = histogram
            if (i + 1) % 3000 == 0:
                print(name, i + 1, "/", len(keys), flush=True)
    np.savez_compressed(DIR / (name + ".npz"), counts=counts)
    print("finished", name, len(keys), flush=True)


def matched(root, workers):
    hashes = {r["instance"]: r["formula_sha256"] for r in read_table(ROOT / "matched/training_inputs.csv.gz")}
    library()
    motifs.count_function()
    with ProcessPoolExecutor(workers) as pool:
        write_features(pool, "matched", sorted(hashes), root, hashes)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--matched", action="store_true")
    p.add_argument("--cache", type=Path)
    p.add_argument("--later", type=Path, required=True)
    p.add_argument("--workers", type=int, default=32)
    a = p.parse_args()
    if a.matched:
        matched(a.later, a.workers)
    elif a.cache:
        build(a.cache, a.later, a.workers)
    else:
        p.error("--cache is required to read the archived CAV arrivals")
