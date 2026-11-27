"""Fit a single-action selector with whole-family outer and inner holdouts on CAV benchmark logs."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from smtselect.data import digest
from smtselect.study.data import put_json, read_table, writer
from . import family_model, single_model
from .family_model import BASES, FamilyPolicy, Regions
from .single_features import DIR as SINGLE, ID_FIELDS
from .single_train import PROGRAM_FOLDS, TEST_FAMILIES, isolated
from .standalone import SOLVERS
from .temporal import origin
from .transfer_data import DIR as TRANSFER, bind_allocation
from .transfer_inputs import Features
from .window_train import historical_times

DIR = TRANSFER.parent / "family_transfer"
GRID = tuple(family_model.options())
STRESS = "five_families"
DEPLOY = "family_transfer300"


def sources():
    files = ([DIR / "PROTOCOL.md", SINGLE / "cav.csv.gz", SINGLE / "cav.npz",
              TRANSFER / "context/archive/index.csv.gz"] +
             [SINGLE / f / "reference.csv.gz" for f in PROGRAM_FOLDS])
    return {p.relative_to(SINGLE.parent).as_posix(): digest(p) for p in files}


def register():
    families = sorted({r["instance"].split("/")[0] for r in read_table(SINGLE / "cav.csv.gz")})
    if len(families) != 12 or not set(TEST_FAMILIES).issubset(families):
        raise ValueError("different historical corpus")
    groups = {f"family{i:02d}": [g] for i, g in enumerate(families)}
    groups[STRESS] = sorted(TEST_FAMILIES)
    put_json(DIR / "partitions.json", dict(families=groups, sources=sources()))
    print(groups, flush=True)


def partitions():
    doc = json.loads((DIR / "partitions.json").read_text())
    if doc["sources"] != sources():
        raise ValueError("changed historical inputs or experimental protocol")
    return doc["families"]


class Corpus:
    def __init__(self):
        store = Features(cross_year=False)
        self.rows = store.tables["cav"]
        whole = store.build(self.rows)
        self.z, self.graph = whole.z, whole.graph
        self.shape = family_model.structure(self.z, self.graph)
        self.family = np.array([r["instance"].split("/")[0] for r in self.rows])
        self.index = {r["instance"]: i for i, r in enumerate(self.rows)}
        self.graph_time = store.preparation


def partition(corpus, families):
    test = np.flatnonzero(np.isin(corpus.family, families))
    held = [corpus.rows[i] for i in test]
    dev = isolated(corpus.rows, held, "single_family")
    train = np.array([corpus.index[r["instance"]] for r in dev])
    clashes = {field: len({r[field] for r in dev} & {r[field] for r in held}) for field in ID_FIELDS}
    if any(clashes.values()) or set(corpus.family[train]) & set(corpus.family[test]):
        raise ValueError("source domain or formula entered two partitions")
    if any(len({r[field] for r in dev}) != len(dev) for field in ID_FIELDS):
        raise ValueError("duplicate training fingerprint")
    checks = dict(test_families=sorted(families), training_families=sorted(set(corpus.family[train])),
                  test=len(held), training=len(dev), matching_identifiers=clashes)
    return train, test, historical_times(dev), checks


def models(z, t, groups, types):
    return {name: single_model.fit(name, False, z, t, np.zeros(len(t)), groups) for name in types}


def validate(corpus, train, t, held_name):
    mask = corpus.family[train] == held_name
    tr, val = train[~mask], train[mask]
    z, zv = corpus.z[tr], corpus.z[val]
    base = models(z, t[~mask], corpus.family[tr], BASES)
    regions = Regions.fit(z, corpus.shape[tr], t[~mask] <= 300, corpus.family[tr])
    nearest = regions.nearest(zv, corpus.shape[val])
    raw = base["boost"].scores(zv)
    references = t[mask] <= 300
    counter = {}
    for spec in GRID:
        selected = (base[spec[1]].choose(zv) if spec[0] == "baseline" else regions.actions(spec, nearest, raw))
        counter[spec] = int(references[np.arange(len(val)), selected].sum())
    return counter


def train(corpus, profile, held_names, workers):
    path = DIR / profile
    path.mkdir(parents=True, exist_ok=True)
    tr, test, t, checks = partition(corpus, held_names)
    put_json(path / "isolation.json", checks)
    domains = checks["training_families"]
    with ThreadPoolExecutor(workers) as pool:
        parts = list(pool.map(lambda f: validate(corpus, tr, t, f), domains))
    counts = {spec: sum(part[spec] for part in parts) for spec in GRID}
    control = max(GRID[:len(BASES)], key=counts.get)
    winner = max(GRID, key=counts.get)
    put_json(path / "validation.json", dict(
        criterion="membership in the successful solver set at 300 seconds", inner_families=domains,
        validation_union=int((t <= 300).any(axis=1).sum()), winner=winner, control=control,
        winner_hits=counts[winner], control_hits=counts[control],
        grid_columns=["mode", "base", "source_smoothing", "distance_cutoff", "margin_or_weight", "cluster_smoothing",
                      "hits", "hits_per_held_family"],
        grid=[[*spec, hits, [part[spec] for part in parts]] for spec, hits in counts.items()]))
    print(profile, held_names, "inner hits", counts[winner], "control", counts[control], winner, flush=True)
    required = {s[1] for s in (control, winner) if s[1]}
    z = corpus.z[tr]
    trained = models(z, t, corpus.family[tr], sorted(required))
    original = trained[control[1]]
    graph = False
    if winner[0] == "baseline":
        policy = trained[winner[1]]
    else:
        regions = Regions.fit(z, corpus.shape[tr], t <= 300, corpus.family[tr])
        if winner[0] == "prior":
            action = family_model.prefer(regions.prior(winner[2]), regions.anchor)
            policy = single_model.SinglePolicy("fixed", int(action))
        else:
            policy = FamilyPolicy(regions, winner, trained.get(winner[1]))
            graph = True
    for fname, rule, richer, spec in (("model.joblib", policy, graph, winner), ("baseline.joblib", original, False, control)):
        joblib.dump(dict(single=rule, graph_context=richer, source=profile, solvers=SOLVERS, name="/".join(map(str, spec)),
                         limit_s=300.0, normalized_solver_input=False), path / fname, compress=3)
    with writer(path / "training.csv.gz", ["instance", "validation_family"]) as out:
        out.writerows(dict(instance=corpus.rows[i]["instance"], validation_family=corpus.family[i]) for i in tr)
    names = ["model.joblib", "baseline.joblib", "isolation.json", "validation.json", "training.csv.gz"]
    if len(test):
        fields = [*ID_FIELDS, "cohort", "program", "solver", "baseline_solver", "preparation_s", "inference_s",
                  "baseline_preparation_s", "baseline_inference_s"]
        with writer(path / "predictions.csv.gz", fields) as out:
            for i in test:
                row = corpus.rows[i]
                zv = corpus.z[i:i+1]
                before = perf_counter()
                anchor = int(original.choose(zv)[0])
                base_s = perf_counter() - before
                g = corpus.graph[i:i+1] if graph else None
                before = perf_counter()
                prediction = int(policy.choose(zv, g)[0]) if graph else int(policy.choose(zv)[0])
                infer = perf_counter() - before
                prep = float(row["feature_s"]) if policy.kind != "fixed" else 0.0
                if graph:
                    prep += corpus.graph_time[row["formula_sha256"]]
                out.writerow({**{key: row[key] for key in ID_FIELDS}, "cohort": corpus.family[i],
                              "program": origin(row["instance"]), "solver": SOLVERS[prediction],
                              "baseline_solver": SOLVERS[anchor], "preparation_s": prep, "inference_s": infer,
                              "baseline_preparation_s": float(row["feature_s"]) if original.kind != "fixed" else 0.0,
                              "baseline_inference_s": base_s})
        names.append("predictions.csv.gz")
    put_json(path / "freeze.json", {f: digest(path / f) for f in names})
    print("frozen", profile, len(test), flush=True)


if __name__ == "__main__":
    bind_allocation()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("register", "train"))
    p.add_argument("--source", nargs="+")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    if a.stage == "register":
        register()
    else:
        mapping = partitions()
        profiles = a.source or list(mapping)
        mapping[DEPLOY] = []
        if not set(profiles) <= set(mapping):
            p.error("unknown historical split")
        with threadpool_limits(1):
            data = Corpus()
            for name in profiles:
                train(data, name, mapping[name], a.workers)
