"""Freeze a solver choice for each new development formula using earlier measurements exclusively."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import joblib
import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits

from smtselect.data import digest
from smtselect.study.data import put_json, read_table, writer
from . import matched
from .conditional_model import AnswerHead, AnswerPolicy, FAMILIES, METHODS, mix
from .context_model import GraphPolicy
from .context_train import fit_parts, isolation, manifest, splits
from .single_features import ID_FIELDS, DIR as SINGLE
from .single_train import PROGRAM_FOLDS
from .standalone import SOLVERS
from .transfer_data import DIR as TRANSFER, DEV, HOSTS
from .transfer_inputs import Features, cohort_features, cross_year
from .transfer_score import verified_manifest
from .window_train import group_weights

DIRECTORY = TRANSFER.parent / "conditional"
PROFILE = "conditional_holdout"
CONTROL = ("graph", "control", 0.0)
OPTIONS = (CONTROL, *((f, m, w) for f in FAMILIES for m in METHODS for w in (0.25, 0.6, 1.0)))
ALL = {f: METHODS for f in FAMILIES}


def answers(sample, sources):
    by_id = {}
    eligible = {r["instance"] for r in sample.rows}
    for path in sources:
        if TRANSFER in path.parents:
            raise ValueError("strictly historical sources required")
        for r in read_table(path):
            k, state = r["instance"], r["status"]
            if k in eligible and state in ("sat", "unsat") and by_id.setdefault(k, state) != state:
                raise ValueError("inconsistent historical answers for " + k)
    values = np.array([{"sat": 1, "unsat": 0, None: -1}[by_id.get(r["instance"])] for r in sample.rows])
    if np.any(np.isfinite(sample.t).any(axis=1) & (values < 0)):
        raise ValueError("missing historical answer")
    return values


def fit(local, old, status, tr, aux, requested):
    base, early, direct = fit_parts(local, old, tr, aux, None, ("boost",), True, True)
    control = GraphPolicy(base, base.anchor, "boost", 0.35, 0.3, early, direct)
    if not requested:
        return control, None, None
    full = tr[local.limits[tr] == 1200.0]
    if not len(full) or not len(aux):
        raise ValueError("missing long or historical training data")
    h1 = AnswerHead.fit(
        np.vstack((local.z[tr], old.z[aux])), sparse.vstack((local.graph[tr], old.graph[aux]), format="csr"),
        np.vstack((local.t[tr] <= 300.0, old.t[aux] <= 300.0)), np.r_[status[0][tr], status[1][aux]],
        np.r_[group_weights(local.groups[tr]), group_weights(old.groups[aux]) * (0.5 * len(tr) / len(aux))],
        requested)
    h2 = AnswerHead.fit(local.z[full], local.graph[full], local.t[full] <= 1200.0, status[0][full],
                        group_weights(local.groups[full]), requested)
    return control, h1, h2


def validation(local, old, status, fold):
    tr, aux, val = fold
    control, early, full = fit(local, old, status, tr, aux, ALL)
    z, graph = local.z[val], local.graph[val]
    base = control.scores(z, graph)
    a = early.scores(z, graph, ALL)
    b = full.scores(z, graph, ALL)
    ref = local.t[val] <= 1200
    hits = {}
    for spec in OPTIONS:
        family, method, weight = spec
        scores = base if not weight else mix(base, a[family, method], b[family, method], weight, control.anchor)
        hits[spec] = int(ref[np.arange(len(val)), scores.argmax(axis=1)].sum())
    return hits


def train(workers):
    directory = DIRECTORY / PROFILE
    directory.mkdir(parents=True, exist_ok=True)
    store = Features()
    local, old, _ = cross_year(store, preliminary=True)
    reserved = verified_manifest(DEV)
    held = store.build(cohort_features(store, reserved, "cav"))
    checks = isolation(local, old, held)
    put_json(directory / "isolation.json", checks)
    folds, cap = splits(local, old)
    status = (answers(local, [matched.DIR / host / "reference.csv.gz" for host in HOSTS[:2]]),
              answers(old, [SINGLE / n / "reference.csv.gz" for n in PROGRAM_FOLDS]))
    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(lambda f: validation(local, old, status, f), folds))
    totals = {k: sum(d[k] for d in results) for k in OPTIONS}
    winner = max(totals, key=totals.get)
    union = int((local.t[local.limits == cap] <= cap).any(axis=1).sum())
    put_json(directory / "validation.json", dict(
        objective="membership in the 1200-second successful set", union=union, winner=winner,
        winner_hits=totals[winner], control_hits=totals[CONTROL],
        columns=["estimator", "label_model", "weight", "hits", "hits_by_fold"],
        grid=[[*k, v, [r[k] for r in results]] for k, v in totals.items()]))
    print("historical validation", totals[winner], "/", union, "control", totals[CONTROL], winner, flush=True)
    manifest(directory, local, old, folds)
    with writer(directory / "training_answers.csv.gz", ["instance", "source", "answer"]) as out:
        for label, sample, truth in zip(("matched", "cav"), (local, old), status):
            for row, observed in zip(sample.rows, truth):
                out.writerow(dict(instance=row["instance"], source=label, answer={-1: "", 0: "unsat", 1: "sat"}[observed]))
    family, method, weight = winner
    control, early, full = fit(local, old, status, np.arange(len(local)), np.arange(len(old)),
                               {family: (method,)} if weight else {})
    policy = AnswerPolicy(control, early, full, family, method, weight) if weight else control
    for file, rule, name in (("model.joblib", policy, "/".join(winner[:2])), ("baseline.joblib", control, "graph_control")):
        joblib.dump(dict(single=rule, graph_context=True, source=PROFILE, solvers=SOLVERS, limit_s=cap,
                         normalized_solver_input=False, name=name), directory / file, compress=3)
    fields = [*ID_FIELDS, "cohort", "program", "solver", "baseline_solver", "preparation_s", "inference_s",
              "baseline_preparation_s", "baseline_inference_s"]
    with writer(directory / "predictions.csv.gz", fields) as out:
        for i, r in enumerate(held.rows):
            z, graph = held.z[i:i + 1], held.graph[i:i + 1]
            before = perf_counter()
            default = int(control.choose(z, graph)[0])
            base_s = perf_counter() - before
            before = perf_counter()
            selected = int(policy.choose(z, graph)[0]) if weight else default
            dt = perf_counter() - before if weight else base_s
            prep = float(r["feature_s"]) + store.preparation[r["formula_sha256"]]
            out.writerow({**{c: r[c] for c in (*ID_FIELDS, "cohort", "program")}, "solver": SOLVERS[selected],
                          "baseline_solver": SOLVERS[default], "preparation_s": prep, "baseline_preparation_s": prep,
                          "inference_s": dt, "baseline_inference_s": base_s})
    names = ("isolation.json", "validation.json", "training.csv.gz", "training_answers.csv.gz",
             "model.joblib", "baseline.joblib", "predictions.csv.gz")
    put_json(directory / "freeze.json", {name: digest(directory / name) for name in names})
    put_json(DIRECTORY / "freeze.json", dict(protocol=digest(DIRECTORY / "PROTOCOL.md"),
             predictions_and_models=digest(directory / "freeze.json"), inputs=digest(TRANSFER / (DEV + "_lock.json"))))
    print("frozen", len(held), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    with threadpool_limits(1):
        train(a.workers)
