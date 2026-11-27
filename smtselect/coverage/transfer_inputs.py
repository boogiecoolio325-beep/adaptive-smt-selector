"""Prepare structural inputs and isolate development before loading historical supervision."""

import hashlib
from dataclasses import dataclass

import numpy as np
from scipy import sparse

from smtselect.study.data import read_table
from . import context_graph, matched
from .single_features import DIR as SINGLE, ID_FIELDS, checked_counts
from .single_model import design
from .single_score import align
from .single_train import isolated, matrix
from .standalone import SOLVERS
from .transfer_data import DIR, DEV, TEST, SESSIONS, program_id
from .window_train import historical_times


@dataclass
class Sample:
    rows: list
    z: np.ndarray
    graph: sparse.csr_matrix
    t: np.ndarray
    limits: np.ndarray
    groups: np.ndarray

    def __len__(self):
        return len(self.rows)


class Features:
    def __init__(self, cross_year=True):
        self.tables = {}
        self.idx = {}
        base = []
        offset = 0
        sources = ("cav", "matched", "later", "sessions") if cross_year else ("cav",)
        for source in sources:
            if source == "sessions":
                rows = read_table(DIR / "sessions_features.csv.gz")
                with np.load(DIR / "sessions_features.npz") as archive:
                    counts = archive["counts"]
                if len(rows) != len(counts) or any(
                    hashlib.sha256(a.astype("<u4").tobytes()).hexdigest() != r["motif_sha256"]
                    for a, r in zip(counts, rows)
                ):
                    raise ValueError("misaligned session graph features")
            else:
                rows = read_table(SINGLE / (source + ".csv.gz"))
                counts = checked_counts(source, rows)
            self.tables[source] = rows
            base.append(design(matrix(rows), counts))
            for i, row in enumerate(rows):
                self.idx[row["instance"], row["formula_sha256"]] = offset + i
            offset += len(rows)
        self.z = np.vstack(base)
        self.graph_index = {}
        self.preparation = {}
        graphs = []
        position = 0
        for section in (("archive", "sessions") if cross_year else ("archive",)):
            index, counts = context_graph.read(section)
            graphs.append(counts)
            for i, r in enumerate(index):
                k = r["formula_sha256"]
                self.graph_index[k] = position + i
                self.preparation[k] = float(r["feature_s"])
            position += len(index)
        self.graph = sparse.vstack(graphs, format="csr")

    def build(self, rows, times=None, limits=None):
        ix = [self.idx[r["instance"], r["formula_sha256"]] for r in rows]
        graph_ix = [self.graph_index[r["formula_sha256"]] for r in rows]
        return Sample(rows, self.z[ix], self.graph[graph_ix], times, limits,
                      np.array([r.get("program") or program_id(r["instance"]) for r in rows]))


def cohort_features(store, manifest, source):
    lookup = {(r["instance"], r["formula_sha256"]): r for r in store.tables[source]}
    return [{**lookup[r["instance"], r["formula_sha256"]], **r} for r in manifest]


def measurements(directory, hosts, manifest):
    """Require the registered formula, solver and host for every observation."""
    records = []
    for host in hosts:
        if not (directory / host / "machine.json").is_file():
            raise ValueError(f"incomplete measurements for {directory.name} on {host}")
        observations = read_table(directory / host / "reference.csv.gz")
        expected = {(r["instance"], solver) for r in manifest if r["node"] == host for solver in SOLVERS}
        if len(observations) != len(expected) or {(r["instance"], r["solver"]) for r in observations} != expected:
            raise ValueError(f"observations differ from the registered sample on {host}")
        records.extend(observations)
    if len(records) != len(manifest) * len(SOLVERS):
        raise ValueError("missing host in observations")
    return records


def cross_year(store, preliminary=False):
    original = [{**r, "cohort": "published_2026", "program": program_id(r["instance"])}
                for r in store.tables["later"]]
    archived = cohort_features(store, read_table(DIR / (TEST + ".csv.gz")), "cav")
    external = cohort_features(store, read_table(DIR / (SESSIONS + ".csv.gz")), "sessions")
    target = original + archived + external
    reserved = {r["program"] for r in archived if r["cohort"] == "unseen_program"}
    reserved.update(r["program"] for r in external)
    old_manifest = read_table(matched.DIR / "training_inputs.csv.gz")
    source_rows = cohort_features(store, old_manifest, "matched")
    extra_inputs = cohort_features(store, read_table(DIR / (DEV + ".csv.gz")), "cav")
    records = measurements(matched.DIR, ("node4", "node5"), old_manifest)
    if not preliminary:
        source_rows += extra_inputs
        records += measurements(DIR / DEV, ("node4", "node5"), extra_inputs)
    local = isolated([r for r in source_rows if program_id(r["instance"]) not in reserved], target, None)
    ids = {r["instance"] for r in local}
    times = align(local, [r for r in records if r["instance"] in ids])
    caps = np.array([float(r["budget_s"]) for r in local])
    old_pool = [r for r in store.tables["cav"] if program_id(r["instance"]) not in reserved]
    # During preliminary development, future matched measurements and their old-version labels are reserved.
    old = isolated(old_pool, target + local + (extra_inputs if preliminary else []), None)
    for field in ID_FIELDS:
        train_ids = {r[field] for r in local + old}
        if train_ids.intersection(r[field] for r in target):
            raise ValueError(f"held-out {field} entered training")
    if reserved & {program_id(r["instance"]) for r in local + old}:
        raise ValueError("a reserved program entered training")
    return (store.build(local, times, caps), store.build(old, historical_times(old), np.full(len(old), 300.0)),
            store.build(target))


def historical_fold(store, profile):
    path = SINGLE / profile
    train = cohort_features(store, read_table(path / "training.csv.gz"), "cav")
    ids = [{k: r[k] for k in ID_FIELDS} for r in read_table(path / "predictions.csv.gz")]
    held = cohort_features(store, ids, "cav")
    times = np.array([[float(r[s]) for s in SOLVERS] for r in train])
    return store.build(train, times, np.full(len(train), 300.0)), store.build(held)
