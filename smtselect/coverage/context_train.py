"""Select a graph-based success predictor by source-held, set-membership validation."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from scipy import sparse
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from smtselect.data import digest
from smtselect.study.data import put_json, writer
from . import context_model, single_model
from .context_model import Baseline, GraphPolicy, METHODS, COMMITTEES
from .single_features import DIR as SINGLE, ID_FIELDS
from .single_train import PROGRAM_FOLDS
from .standalone import SOLVERS
from .transfer_data import DIR, bind_allocation, program_id
from .transfer_inputs import Features, cross_year, historical_fold
from .window_train import components, group_weights

PRIMARY = "structure_primary"
BASELINE = ("baseline", 1.0, 0.0)
SPECS = ("single_family", *PROGRAM_FOLDS)


def splits(local, old):
    cap = 1200.0 if old is not None else 300.0
    full = np.flatnonzero(local.limits == cap)
    folds = []
    for _, vi in GroupKFold(4).split(full, groups=local.groups[full]):
        validation = full[vi]
        held = np.unique(local.groups[validation])
        train = np.flatnonzero(~np.isin(local.groups, held))
        auxiliary = np.flatnonzero(~np.isin(old.groups, held)) if old is not None else None
        folds.append((train, auxiliary, validation))
    return folds, cap


def fit_parts(local, old, tr, aux, prior, methods, early, full):
    if old is None:
        kind, use_times, bias, membership = prior
        costs = (np.zeros(len(tr)) if membership else
                 np.array([float(local.rows[i]["feature_s"]) for i in tr]))
        rule = single_model.fit(kind, use_times, local.z[tr], local.t[tr], costs, local.groups[tr])
        base = Baseline(rule, rule.anchor, False, bias)
        head = (context_model.fit_head(local.z[tr], local.graph[tr], local.t[tr] <= 300.0,
                                      group_weights(local.groups[tr]), methods) if full else None)
        return base, None, head

    anchor, first, _, _ = components("boost", local, old, tr, aux, need_direct=False, need_late=False,
                                     source_flags=(True,))
    base = Baseline(first[True], anchor, True)
    short_head = direct_head = None
    if early:
        w = group_weights(local.groups[tr])
        historical_weight = group_weights(old.groups[aux]) * (0.5 * len(tr) / len(aux))
        short_head = context_model.fit_head(
            np.vstack((local.z[tr], old.z[aux])), sparse.vstack((local.graph[tr], old.graph[aux]), format="csr"),
            np.vstack((local.t[tr] <= 300.0, old.t[aux] <= 300.0)), np.r_[w, historical_weight], methods,
        )
    if full:
        long = tr[local.limits[tr] == 1200.0]
        direct_head = context_model.fit_head(local.z[long], local.graph[long], local.t[long] <= 1200.0,
                                             group_weights(local.groups[long]), methods)
    return base, short_head, direct_head


def choices(cross):
    yield BASELINE
    for method in (*METHODS, *COMMITTEES):
        for full_weight in ((1.0, 0.0, 0.35, 0.7) if cross else (1.0,)):
            for graph_weight in (0.3, 0.6, 1.0):
                yield method, full_weight, graph_weight


def validation(local, old, fold, prior, cap):
    tr, aux, va = fold
    base, early, direct = fit_parts(local, old, tr, aux, prior, METHODS, old is not None, True)
    raw = base.scores(local.z[va])
    terms = [{}, direct.predict(local.z[va], local.graph[va], METHODS)]
    if early is not None:
        terms[0] = early.predict(local.z[va], local.graph[va], METHODS)
    reference = local.t[va] <= cap
    counts = {}
    for spec in choices(old is not None):
        method, mix, weight = spec
        values = (1.0 - weight) * raw
        if weight:
            for alpha, outputs in zip((1 - mix, mix), terms):
                if alpha:
                    values += weight * alpha * context_model.average(outputs, method)
        if weight:
            values[:, base.anchor] += 1e-9
        counts[spec] = int(reference[np.arange(len(va)), values.argmax(axis=1)].sum())
    return counts


def manifest(path, local, old, folds):
    assignment = {idx: fold for fold, (_, _, test) in enumerate(folds) for idx in test}
    fields = [*ID_FIELDS, "source", "program", "budget_s", "validation_fold", *SOLVERS]
    with writer(path / "training.csv.gz", fields) as out:
        for label, sample in (("matched" if old is not None else "cav", local), ("cav", old)):
            if sample is None:
                continue
            for i, r in enumerate(sample.rows):
                out.writerow({
                    **{k: r[k] for k in ID_FIELDS}, "source": label, "program": sample.groups[i],
                    "budget_s": sample.limits[i],
                    "validation_fold": assignment.get(i, -1) if sample is local else -1,
                    **dict(zip(SOLVERS, sample.t[i])),
                })


def isolation(local, old, held):
    trains = local.rows + (old.rows if old is not None else [])
    groups = {program_id(r["instance"]) for r in trains}
    reports = {}
    for name in sorted({r.get("cohort", "cav") for r in held.rows}):
        rows = [r for r in held.rows if r.get("cohort", "cav") == name]
        collisions = {k: len({r[k] for r in rows} & {r[k] for r in trains}) for k in ID_FIELDS}
        held_groups = {r.get("program") or program_id(r["instance"]) for r in rows}
        reports[name] = dict(formulas=len(rows), programs=len(held_groups),
                             matching_identifiers=collisions, shared_programs=len(held_groups & groups))
        if any(collisions.values()) or (name in ("unseen_program", "new_session", "cav") and held_groups & groups):
            raise ValueError(f"incorrect isolation for {name}")
    return reports


def train(profile, workers, preliminary=None):
    cross = profile == PRIMARY
    store = Features(cross_year=cross)
    if cross:
        local, old, held = cross_year(store, preliminary=preliminary is not None)
        prior = None
    else:
        local, held = historical_fold(store, profile)
        old = None
        if profile == "single_family":
            local.groups = np.array([r["instance"].split("/")[0] for r in local.rows])
        kind, use_times, bias, _ = json.loads((SINGLE / profile / "validation.json").read_text())["winner"]
        prior = kind, use_times, bias, profile in PROGRAM_FOLDS
    folds, cap = splits(local, old)
    name = PRIMARY if cross else "structure_" + profile
    path = preliminary if preliminary is not None else DIR / name
    path.mkdir(parents=True, exist_ok=True)
    checks = isolation(local, old, held)
    put_json(path / "isolation.json", checks)
    with ThreadPoolExecutor(workers) as pool:
        values = list(pool.map(lambda f: validation(local, old, f, prior, cap), folds))
    totals = {spec: sum(v[spec] for v in values) for spec in choices(cross)}
    winner = max(totals, key=totals.get)
    union = int((local.t[local.limits == cap] <= cap).any(axis=1).sum())
    put_json(path / "validation.json", dict(
        criterion="selected solver belongs to the successful set within the full reference budget",
        cutoff_s=cap, folds=4, union=union, winner=winner, hits=totals[winner], baseline_hits=totals[BASELINE],
        columns=["method", "full_weight", "graph_weight", "hits", "hits_per_fold"],
        grid=[[*key, hits, [v[key] for v in values]] for key, hits in totals.items()],
    ))
    print(name, "historical validation", totals[winner], "/", union, "baseline", totals[BASELINE], winner, flush=True)
    if preliminary is not None:
        return
    manifest(path, local, old, folds)
    method, blend, weight = winner
    models = context_model.members(method) if weight else ()
    base, early, direct = fit_parts(local, old, np.arange(len(local)), np.arange(len(old)) if cross else None,
                                    prior, models, weight > 0 and blend < 1, weight > 0 and blend > 0)
    candidate = GraphPolicy(base, base.anchor, method, blend, weight, early, direct) if weight else base
    for f, policy, active in (("model.joblib", candidate, bool(weight)), ("baseline.joblib", base, False)):
        joblib.dump(dict(single=policy, source=name, graph_context=active, solvers=SOLVERS, limit_s=cap,
                         normalized_solver_input=False, name=method if active else "historical_baseline"),
                    path / f, compress=3)
    fields = [*ID_FIELDS, "cohort", "program", "solver", "baseline_solver",
              "preparation_s", "inference_s", "baseline_preparation_s", "baseline_inference_s"]
    with writer(path / "predictions.csv.gz", fields) as out:
        for i, r in enumerate(held.rows):
            z = held.z[i:i + 1]
            g = held.graph[i:i + 1]
            start = perf_counter()
            control = int(base.choose(z)[0])
            base_cost = perf_counter() - start
            start = perf_counter()
            selected = int(candidate.choose(z, g)[0]) if weight else control
            cost = perf_counter() - start if weight else base_cost
            prep = float(r["feature_s"])
            out.writerow({
                **{k: r[k] for k in ID_FIELDS}, "cohort": r.get("cohort", "cav"), "program": held.groups[i],
                "solver": SOLVERS[selected], "baseline_solver": SOLVERS[control],
                "preparation_s": prep + (store.preparation[r["formula_sha256"]] if weight else 0.0),
                "inference_s": cost, "baseline_preparation_s": prep, "baseline_inference_s": base_cost,
            })
    files = ("model.joblib", "baseline.joblib", "predictions.csv.gz", "training.csv.gz", "validation.json", "isolation.json")
    put_json(path / "freeze.json", {f: digest(path / f) for f in files})
    print("frozen", name, len(held), flush=True)


if __name__ == "__main__":
    bind_allocation()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", choices=(PRIMARY, *SPECS), default=PRIMARY)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--preliminary", type=Path, help="develop on previous historical measurements only")
    a = p.parse_args()
    with threadpool_limits(1):
        train(a.source, a.workers, a.preliminary)
