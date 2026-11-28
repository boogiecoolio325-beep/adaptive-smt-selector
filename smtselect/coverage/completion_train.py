"""Fit censored completion and action-ranking models with isolated source-program validation."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits

from smtselect.data import digest
from smtselect.study.data import put_json, read_table, writer
from . import completion_model as models, context_model, context_train, matched
from .completion_data import DIR, HOSTS, verified_manifest
from .single_features import DIR as SINGLE, ID_FIELDS
from .single_score import align
from .single_train import isolated
from .standalone import DIR as STRICT, LIMIT, SOLVERS
from .transfer_data import DIR as TRANSFER, bind_allocation, disjoint, program_id, signatures
from .transfer_inputs import Features, cohort_features, measurements
from .window_train import group_weights, historical_times

NAME = "completion_primary"
CONTROL = ("control", 0, 0.0, 0.0)


def historical(store):
    manifests, records = [], []
    old = read_table(matched.DIR / "training_inputs.csv.gz")
    manifests.extend(cohort_features(store, old, "matched"))
    records.extend(measurements(matched.DIR, HOSTS[:2], old))
    for stage, hosts, source in (("development", HOSTS[:2], "cav"), ("archive_test", HOSTS, "cav"),
                                 ("session_test", HOSTS, "sessions")):
        rows = read_table(TRANSFER / (stage + ".csv.gz"))
        manifests.extend(cohort_features(store, rows, source))
        records.extend(measurements(TRANSFER / stage, hosts, rows))
    original = [{**r, "program": program_id(r["instance"]), "budget_s": LIMIT}
                for r in store.tables["later"]]
    manifests.extend(original)
    records.extend(read_table(STRICT / "reference.csv.gz"))
    return manifests, records


def datasets(preliminary=False):
    store = Features()
    held = cohort_features(store, verified_manifest("test"), "cav")
    development = cohort_features(store, verified_manifest("development"), "cav")
    reserved = {r["program"] for r in held if r["cohort"] == "unseen_program"}
    rows, records = historical(store)
    if not preliminary:
        rows.extend(development)
        records.extend(measurements(DIR / "development", HOSTS[:2], development))
    candidates = isolated([r for r in rows if program_id(r["instance"]) not in reserved], held, None)
    forbidden = signatures(held)
    local = []
    # A complete measurement is retained ahead of a censored duplicate of the same structure.
    for row in sorted(candidates, key=lambda r: (-float(r["budget_s"]), r["instance"])):
        if disjoint(row, forbidden):
            local.append(row)
            for key, values in zip(ID_FIELDS, forbidden):
                values.add(row[key])
    ids = {r["instance"] for r in local}
    times = align(local, [r for r in records if r["instance"] in ids])
    caps = np.array([float(r["budget_s"]) for r in local])
    auxiliary = isolated([r for r in store.tables["cav"] if program_id(r["instance"]) not in reserved],
                         held + local + (development if preliminary else []), None)
    old_t = historical_times(auxiliary)
    return (store, store.build(local, times, caps),
            store.build(auxiliary, old_t, np.full(len(auxiliary), 300.0)), store.build(held))


def choices():
    yield CONTROL
    for method in models.METHODS:
        for depth in models.DEPTHS:
            windows = (0.0, 0.5, 1.0) if method in models.SET_METHODS else (1.0,)
            for full in windows:
                for strength in (0.25, 0.5, 1.0):
                    yield method, depth, full, strength


def combined(local, old, train, auxiliary):
    z = np.vstack((local.z[train], old.z[auxiliary]))
    g = sparse.vstack((local.graph[train], old.graph[auxiliary]), format="csr")
    times = np.vstack((local.t[train], old.t[auxiliary]))
    limits = np.r_[local.limits[train], old.limits[auxiliary]]
    weights = np.r_[group_weights(local.groups[train]),
                    group_weights(old.groups[auxiliary]) * (0.5 * len(train) / max(1, len(auxiliary)))]
    archived = np.r_[np.zeros(len(train)), np.ones(len(auxiliary))]
    return z, g, times, limits, weights, archived


def fit_heads(method, depth, x, times, limits, weights, archived, windows=(True, True)):
    if method in models.SET_METHODS:
        short = (models.fit_head(method, depth, x, times, np.minimum(limits, 300), weights, archived)
                 if windows[0] else None)
        full = (limits == LIMIT) & (archived == 0)
        long = (models.fit_head(method, depth, x[full], times[full], limits[full], weights[full], archived[full])
                if windows[1] else None)
        return short, long
    return None, models.fit_head(method, depth, x, times, limits, weights, archived)


def validate(local, old, fold):
    train, auxiliary, validation = fold
    z, graph, times, limits, weights, archived = combined(local, old, train, auxiliary)
    observed = times <= limits[:, None]
    transform = context_model.Transform.fit(z, graph, observed, weights)
    x, _ = transform.views(z, graph, True, False)
    v, _ = transform.views(local.z[validation], local.graph[validation], True, False)
    # Retain all old method configurations so its refit receives its original development search.
    base, early, full = context_train.fit_parts(local, old, train, auxiliary, None, context_model.METHODS, True, True)
    values = base.scores(local.z[validation])
    early_values = early.predict(local.z[validation], local.graph[validation], context_model.METHODS)
    full_values = full.predict(local.z[validation], local.graph[validation], context_model.METHODS)
    controls = {}
    for method, late, weight in context_train.choices(True):
        scores = (1 - weight) * values
        if weight:
            scores += weight * ((1 - late) * context_model.average(early_values, method) +
                                late * context_model.average(full_values, method))
        scores[:, base.anchor] += 1e-9
        controls[method, late, weight] = scores
    outputs = {}
    for method in models.METHODS:
        for depth in models.DEPTHS:
            heads = fit_heads(method, depth, x, times, limits, weights, archived)
            outputs[method, depth] = tuple(context_model.centered(h.scores(v)) if h is not None else None for h in heads)
            print("validated", len(validation), method, depth, flush=True)
    return validation, base.anchor, controls, outputs


def selection(local, results):
    control_scores = {spec: 0 for spec in context_train.choices(True)}
    for ids, _, controls, _ in results:
        valid = local.t[ids] <= LIMIT
        for spec, scores in controls.items():
            control_scores[spec] += int(valid[np.arange(len(ids)), scores.argmax(axis=1)].sum())
    control_spec = max(control_scores, key=control_scores.get)
    per_fold = []
    for ids, anchor, controls, outputs in results:
        control = controls[control_spec]
        valid = local.t[ids] <= LIMIT
        hits = {CONTROL: int(valid[np.arange(len(ids)), control.argmax(axis=1)].sum())}
        for spec in choices():
            if spec == CONTROL:
                continue
            method, depth, late, weight = spec
            early, full = outputs[method, depth]
            learned = ((1 - late) * early if late < 1 else 0) + (late * full if late else 0)
            values = (1 - weight) * control + weight * learned
            values[:, anchor] += 1e-9
            hits[spec] = int(valid[np.arange(len(ids)), values.argmax(axis=1)].sum())
        per_fold.append(hits)
    totals = {spec: sum(f[spec] for f in per_fold) for spec in choices()}
    return max(totals, key=totals.get), control_spec, totals, per_fold, control_scores


def fit_control(local, old, specification):
    method, late, weight = specification
    active = context_model.members(method) if weight else ()
    base, early, full = context_train.fit_parts(local, old, np.arange(len(local)), np.arange(len(old)),
                                              None, active, weight > 0 and late < 1, weight > 0 and late > 0)
    # A graph-compatible wrapper gives one serving interface to all selected controls.
    return context_model.GraphPolicy(base, base.anchor, method, late, weight, early, full)


def train(workers, preliminary=None):
    root = DIR.parents[2]
    implementation = {str(p.relative_to(root)): digest(p)
                      for extension in ("*.py", "*.cpp") for p in sorted((root / "smtselect").rglob(extension))}
    implementation["requirements.txt"] = digest(root / "requirements.txt")
    store, local, old, held = datasets(preliminary=preliminary is not None)
    folds, _ = context_train.splits(local, old)
    path = preliminary if preliminary is not None else DIR / NAME
    path.mkdir(parents=True, exist_ok=True)
    checks = context_train.isolation(local, old, held)
    put_json(path / "isolation.json", checks)
    print("training", len(local), "full", int((local.limits == LIMIT).sum()), "auxiliary", len(old), flush=True)
    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(lambda f: validate(local, old, f), folds))
    winner, control_spec, totals, per_fold, control_scores = selection(local, results)
    full = local.limits == LIMIT
    report = dict(criterion="chosen action belongs to the observed full-budget successful set", folds=4,
                  training=len(local), full_budget=int(full.sum()), union=int((local.t[full] <= LIMIT).any(axis=1).sum()),
                  winner=winner, hits=totals[winner], control_hits=totals[CONTROL], control_specification=control_spec,
                  columns=["method", "depth", "full_weight", "learned_weight", "hits", "fold_hits"],
                  grid=[[*key, total, [fold[key] for fold in per_fold]] for key, total in totals.items()],
                  control_grid=[[*key, total] for key, total in control_scores.items()])
    put_json(path / "validation.json", report)
    print("selected", winner, totals[winner], "/", report["union"], "control", totals[CONTROL], flush=True)
    if preliminary is not None:
        return
    put_json(path / "implementation.json", implementation)
    context_train.manifest(path, local, old, folds)
    control = fit_control(local, old, control_spec)
    policy = control
    if winner != CONTROL:
        method, depth, late, strength = winner
        z, graph, times, limits, weights, archived = combined(local, old, np.arange(len(local)), np.arange(len(old)))
        transform = context_model.Transform.fit(z, graph, times <= limits[:, None], weights)
        x, _ = transform.views(z, graph, True, False)
        heads = fit_heads(method, depth, x, times, limits, weights, archived, (late < 1, late > 0))
        policy = models.CompletionPolicy(transform, heads, control, late, strength, control.anchor)
    for filename, rule in (("model.joblib", policy), ("baseline.joblib", control)):
        joblib.dump(dict(single=rule, source=NAME, graph_context=True, solvers=SOLVERS, limit_s=LIMIT,
                         normalized_solver_input=False, name="/".join(map(str, winner)) if filename == "model.joblib" else "graph_control"),
                    path / filename, compress=3)
    fields = [*ID_FIELDS, "cohort", "program", "solver", "baseline_solver", "preparation_s", "inference_s",
              "baseline_preparation_s", "baseline_inference_s"]
    with writer(path / "predictions.csv.gz", fields) as out:
        for i, row in enumerate(held.rows):
            z, graph = held.z[i:i + 1], held.graph[i:i + 1]
            started = perf_counter()
            previous = int(control.choose(z, graph)[0])
            base_cost = perf_counter() - started
            started = perf_counter()
            chosen = int(policy.choose(z, graph)[0])
            cost = perf_counter() - started
            prep = float(row["feature_s"]) + store.preparation[row["formula_sha256"]]
            out.writerow({**{k: row[k] for k in ID_FIELDS}, "cohort": row["cohort"], "program": row["program"],
                          "solver": SOLVERS[chosen], "baseline_solver": SOLVERS[previous], "preparation_s": prep,
                          "inference_s": cost, "baseline_preparation_s": prep, "baseline_inference_s": base_cost})
    if any(digest(root / name) != sha for name, sha in implementation.items()):
        raise ValueError("training implementation changed during this fit")
    names = ("model.joblib", "baseline.joblib", "predictions.csv.gz", "training.csv.gz", "validation.json", "isolation.json",
             "implementation.json")
    put_json(path / "freeze.json", {n: digest(path / n) for n in names})
    print("frozen", len(held), "single actions", flush=True)


if __name__ == "__main__":
    bind_allocation()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--preliminary", type=Path)
    args = parser.parse_args()
    with threadpool_limits(1):
        train(args.workers, args.preliminary)
