"""Fit only on development trials, freeze one choice per formula, and score a later timing run."""

import json
from dataclasses import asdict, replace
from time import perf_counter

import joblib
import numpy as np
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from smtselect.data import digest
from smtselect.features import FEATURES
from smtselect.study.data import label_fields, put_json, read_table, writer
from smtselect.study.models import LEGACY, fit as fit_cost
from smtselect.study.train import runtimes

from .local import LIMIT, LOCAL, ROOT
from .models import Config, make, winners
from .panel import PANEL, capped, check_panel_lock
from .score import base_accuracy, case_metrics, cluster_evidence
from .train import array, choice, classification
from .tree import TreeRoute, settings


def timings(stage, ids):
    from .profiles import collapse_local, encode

    entries = collapse_local(PANEL / f"{stage}_runs.csv.gz")
    if set(entries) != set(ids):
        raise ValueError(f"incomplete {stage} timing records")
    rows = [encode(k, entries[k], LOCAL) for k in ids]
    with writer(PANEL / f"{stage}_labels.csv.gz", ["instance", *label_fields(LOCAL)]) as out:
        out.writerows(rows)
    return runtimes(rows, LOCAL)


def counts_for_groups(route):
    g = route.clusters
    descriptions = []
    for i in range(len(g.sizes)):
        prob = g.probabilities(np.array([i]))[0]
        descriptions.append(
            dict(
                cluster=i,
                training_formulas=int(g.sizes[i]),
                unique_winner_counts=g.counts[i].tolist(),
                winner=LOCAL[prob.argmax()],
                estimated_probabilities=prob.tolist(),
                conditions=g.paths[i],
            )
        )
    return descriptions


def fit():
    with threadpool_limits(limits=1):
        fit_single_thread()


def fit_single_thread():
    dev, test = [read_table(PANEL / f"{s}_features.csv.gz") for s in ("development", "test")]
    for field in ("family", "instance", "formula_sha256", "structure_sha256", "normalized_sha256"):
        if {r[field] for r in dev} & {r[field] for r in test}:
            raise ValueError(f"training/test overlap: {field}")
    x, xt = array(dev), array(test)
    groups = np.array([r["family"] for r in dev])
    wall, ans = timings("development", [r["instance"] for r in dev])
    y, times = winners(wall, ans, LIMIT)
    options = settings()
    oof = {c: np.full(len(dev), -1, int) for c in options}
    folds = np.zeros(len(dev), int)
    for f, (train, valid) in enumerate(GroupKFold(4).split(x, groups=groups)):
        folds[valid] = f
        for c in options:
            rule = TreeRoute.fit(c, x[train], y[train], groups[train])
            oof[c][valid] = rule.predict(x[valid])[0].argmax(axis=1)
    scores = {c.key: classification(y, oof[c], groups) for c in options}
    conf = choice(scores, options)
    eligible_ids = set(capped(dev, 48))
    small = np.array([r["instance"] in eligible_ids for r in dev])
    routes = dict(
        cluster=TreeRoute.fit(conf, x, y, groups),
        raw_direct=TreeRoute.fit(replace(conf, view="raw"), x, y, groups),
        small_tree=TreeRoute.fit(conf, x[small], y[small], groups[small]),
        local255=joblib.load(ROOT / "local/model.joblib")["routes"]["cluster"],
    )
    heads = {}
    for role in ("paper_pwc", "paper_ehm", "majority"):
        kind = Config("raw" if role == "majority" else "normalized", role)
        routes[role] = make(kind, x, y, times, heads, {}, LIMIT)
    old = fit_cost(LEGACY, x[:, : len(FEATURES)], wall, ans, groups, LIMIT)
    put_json(
        PANEL / "validation.json",
        dict(
            config=asdict(conf),
            scores=scores,
            small_development=int(small.sum()),
            family_folds={g: int(folds[groups == g][0]) for g in np.unique(groups)},
        ),
    )
    clusters = counts_for_groups(routes["cluster"])
    put_json(PANEL / "clusters.json", clusters)
    joblib.dump(
        dict(profile="panel", solvers=LOCAL, limit_s=LIMIT, normalized_solver_input=True, routes=routes),
        PANEL / "model.joblib",
        compress=3,
    )
    frozen = {key: route.predict(xt)[0].argmax(axis=1) for key, route in routes.items()}
    frozen["old_cost"] = old.costs(xt[:, : len(FEATURES)]).argmin(axis=1)
    primary = routes["cluster"]
    primary.predict(xt[:1])
    with writer(PANEL / "test_predictions.csv.gz", ["instance", *frozen, "group", "inference_s"]) as out:
        for i, row in enumerate(test):
            start = perf_counter()
            p, g = primary.predict(xt[i : i + 1])
            elapsed = perf_counter() - start
            if int(p[0].argmax()) != frozen["cluster"][i]:
                raise ValueError("batch/online mismatch")
            out.writerow(
                dict(
                    instance=row["instance"],
                    **{k: int(v[i]) for k, v in frozen.items()},
                    group=int(g[0]),
                    inference_s=elapsed,
                )
            )
    files = (
        "PROTOCOL.md",
        "development_features.csv.gz",
        "test_features.csv.gz",
        "normalization.csv.gz",
        "development_labels.csv.gz",
        "development_runs.csv.gz",
        "development_runs_machine.json",
        "validation.json",
        "clusters.json",
        "model.joblib",
        "test_predictions.csv.gz",
    )
    put_json(PANEL / "freeze.json", {k: digest(PANEL / k) for k in files})
    print(conf.key, scores[conf.key], flush=True)


def score():
    check_panel_lock()
    rows = read_table(PANEL / "test_predictions.csv.gz")
    ids = [r["instance"] for r in rows]
    features = read_table(PANEL / "test_features.csv.gz")
    norm = read_table(PANEL / "normalization.csv.gz")
    if any([r["instance"] for r in t] != ids for t in (features, norm)):
        raise ValueError("panel prediction and timing identifiers differ")
    wall, ans = timings("test", ids)
    y, times = winners(wall, ans, LIMIT)
    families = np.array([r["family"] for r in features])
    roles = [c for c in rows[0] if c not in ("instance", "group", "inference_s")]
    predictions = {k: np.array([int(r[k]) for r in rows]) for k in roles}
    majority = predictions["majority"]
    scores = {k: base_accuracy(y, p, families, majority) for k, p in predictions.items()}
    per_family = {
        g: {
            k: classification(y[families == g], p[families == g], families[families == g])
            for k, p in predictions.items()
        }
        for g in np.unique(families)
    }
    metadata = json.loads((PANEL / "clusters.json").read_text())
    evidence = cluster_evidence(
        np.array([int(r["group"]) for r in rows]), y, predictions["cluster"], LOCAL, metadata
    )
    prep = np.array([float(r["feature_s"]) for r in features])
    inference = np.array([float(r["inference_s"]) for r in rows])
    staging = np.array([float(r["stage_s"]) for r in norm])
    fixed = staging + np.array([float(r["normalization_s"]) for r in norm])
    elapsed = {"cluster": case_metrics(wall, ans, predictions["cluster"], prep + staging + inference, LIMIT)}
    elapsed.update({s: case_metrics(wall, ans, i, fixed, LIMIT) for i, s in enumerate(LOCAL)})
    solver_only = {k: case_metrics(wall, ans, p, 0, LIMIT) for k, p in predictions.items()}
    solver_only.update({s: case_metrics(wall, ans, i, 0, LIMIT) for i, s in enumerate(LOCAL)})
    unique = y >= 0
    best = times.min(axis=1)
    good = np.isfinite(best)
    hist = np.bincount(y[unique], minlength=3)
    report = dict(
        source="panel",
        limit_s=LIMIT,
        total=len(y),
        eligible=int(unique.sum()),
        all_failed=int((~good).sum()),
        valid_ties=int((good & ~unique).sum()),
        winner_counts=hist.tolist(),
        solvers=LOCAL,
        development_majority=LOCAL[majority[0]],
        test_best_constant_accuracy=float(hist.max() / hist.sum()),
        scores=scores,
        family_results=per_family,
        cluster_evidence={"cluster": evidence},
        all_case_performance=elapsed,
        solver_only_performance=solver_only,
        mean_preprocessing_s=float(prep.mean()),
        mean_fixed_preparation_s=float(fixed.mean()),
        mean_inference_s=float(inference.mean()),
        oracle=dict(solved=int(good.sum()), mean_par2_s=float(np.where(good, best, 2 * LIMIT).mean())),
    )
    put_json(PANEL / "results.json", report)
    print(report["eligible"], {k: round(v["accuracy"], 4) for k, v in scores.items()}, flush=True)
