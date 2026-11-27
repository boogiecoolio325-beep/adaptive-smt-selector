"""Build the chronology and test exclusion masks before admitting any solver labels."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from smtselect.data import DATASET, DATASET_2026, SOLVERS, SOLVERS_2026
from smtselect.features import FEATURES
from smtselect.study.data import ROOT as OLD, fingerprint, read_table
from .data import FAST, SOURCES
from .features import ROOT
from .motifs import DIR
from .temporal import SIGNATURES, origin
from .motif_model import design


@dataclass
class Collection:
    keys: list
    groups: np.ndarray
    z: np.ndarray
    targets: np.ndarray
    primary: np.ndarray
    sources: list
    meta: dict
    held: list
    held_z: np.ndarray
    held_overhead: np.ndarray


def held_ids(name):
    return [r["instance"] for r in read_table(ROOT / "official" / name / "predictions.csv.gz")]


def solved(row, solvers, cap, overhead):
    return np.array(
        [
            r in ("sat", "unsat") and float(row[s + "_wall_s"]) + overhead <= cap
            for s in solvers
            for r in [row[s + "_result"]]
        ],
        float,
    )


def collect(profile):
    strict = profile == "graph25"
    rolling = profile == "rolling26"
    held25, held26 = held_ids("family25"), held_ids("cross26")
    held = held25 if strict else held26
    group = (lambda k: k.split("/")[0]) if strict else origin
    banned_groups = set() if rolling else {group(k) for k in held}
    records = read_table(DIR / "manifest.csv.gz")
    counts = np.load(DIR / "counts.npz")["counts"]
    if len(records) != len(counts):
        raise ValueError("motif manifest size mismatch")
    index = {r["instance"]: i for i, r in enumerate(records)}
    historical = {}
    for part in ("development", "test"):
        historical.update({r["instance"]: r for r in read_table(FAST / (part + "_features.csv.gz"))})
    official = {}
    before = {}
    for table in (DATASET_2026, DATASET):
        for r in read_table(table):
            official[r["instance"]] = r
            if table == DATASET:
                before[r["instance"]] = r
    canonical = {r["instance"]: r["normalized_sha256"] for r in read_table(SIGNATURES)}
    meta = {}
    rows = {}
    for i, m in enumerate(records):
        k = m["instance"]
        row = official.get(k) or historical[k]
        if row["formula_sha256"] != m["formula_sha256"]:
            raise ValueError("feature/label edition mismatch: " + k)
        norm = canonical[k] if k in canonical else row["normalized_sha256"]
        meta[k] = (k, row["formula_sha256"], norm, fingerprint(row), m["motif_sha256"])
        rows[k] = row
    forbidden = [set() for _ in range(5)]

    def exclude(k):
        for seen, v in zip(forbidden, meta[k]):
            seen.add(v)

    reserved = set(held26) if rolling else set(held25) | set(held26)
    for k in reserved:
        exclude(k)

    def elapsed(k):
        raw = rows[k]
        # Older structural records contain the full raw+normalized extraction time.
        return float(raw["feature_s"]) + float(records[index[k]]["feature_s"])

    def matrix(keys):
        x = np.array([[float(rows[k][c]) for c in FEATURES] for k in keys])
        return design(x, counts[[index[k] for k in keys]])

    sources = defaultdict(dict)
    precedence = {"comp22": 0.4, "comp23": 0.6, "comp24": 1.0, "cav25": 0.6}
    for src in precedence:
        cap, solvers = SOURCES[src]
        for table in (
            FAST / src / "development.csv.gz",
            (OLD if src in ("comp24", "cav25") else FAST) / src / "test_labels.csv.gz",
        ):
            for r in read_table(table):
                k = r["instance"]
                # Original snapshots from distinct editions can share the same path.
                if k in historical and historical[k]["formula_sha256"] == meta[k][1]:
                    sources[k][src] = (r, cap, solvers)
    keys, targets, primary, origins = [], [], [], []
    for k in sorted(set(before) | set(sources), key=lambda v: (v not in before, v)):
        if group(k) in banned_groups or any(v in seen for v, seen in zip(meta[k], forbidden)):
            continue
        exclude(k)
        if k in before:
            value = solved(before[k], SOLVERS, 1200.0, elapsed(k))
            names = "comp25"
        else:
            values = [solved(r, solvers, cap, elapsed(k)) for r, cap, solvers in sources[k].values()]
            value = np.average(values, axis=0, weights=[precedence[n] for n in sources[k]])
            names = "|".join(sorted(sources[k]))
        keys.append(k)
        targets.append(value)
        primary.append(k in before)
        origins.append(names)
    return Collection(
        keys,
        np.array([group(k) for k in keys]),
        matrix(keys),
        np.array(targets),
        np.array(primary),
        origins,
        meta,
        held,
        matrix(held),
        np.array([elapsed(k) for k in held]),
    )


def evaluation(profile, held):
    table, names = (DATASET, SOLVERS) if profile == "graph25" else (DATASET_2026, SOLVERS_2026)
    index = {r["instance"]: r for r in read_table(table)}
    wall = np.array([[float(index[k][s + "_wall_s"]) for s in names] for k in held])
    ans = np.array([[index[k][s + "_result"] in ("sat", "unsat") for s in names] for k in held])
    return wall, ans, names
