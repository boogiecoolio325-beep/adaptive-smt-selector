"""Choose fastest classifiers on grouped development OOF predictions and lock all test choices."""

import argparse
import json
from dataclasses import asdict
from time import perf_counter

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from threadpoolctl import threadpool_limits

from smtselect.data import digest
from smtselect.features import FEATURES
from smtselect.study.data import ROOT as PREVIOUS, SOURCES as HIST, put_json, read_table, writer
from smtselect.study.models import LEGACY, fit as fit_cost
from smtselect.study.train import runtimes
from .local import ROOT
from .models import Config, grid, make, winners
from .preprocess import FEATURE_COLUMNS
from .profiles import PROFILES

ROLES = (
    "selected",
    "cluster",
    "cluster_only",
    "raw_cluster_only",
    "normalized_direct",
    "raw_direct",
    "majority",
    "paper_pwc",
    "paper_ehm",
    "paper_cluster",
)
TIMED = ("selected", "cluster", "cluster_only")
LOCKED = (
    "development.csv.gz",
    "test_ids.csv.gz",
    "validation.json",
    "clusters.json",
    "model.joblib",
    "test_predictions.csv.gz",
    "ablation_predictions.csv.gz",
    "ablation_validation.json",
)


def feature_index(path):
    return {r["instance"]: r for r in read_table(path)}


def array(rows):
    return np.array([[float(r[c]) for c in FEATURE_COLUMNS] for r in rows])


def classification(y, choices, groups):
    keep = y >= 0
    if not keep.any():
        return dict(
            eligible=0,
            correct=0,
            accuracy=None,
            family_accuracy=None,
            macro_f1=None,
            confusion=np.zeros((3, 3), int).tolist(),
        )
    y, p, g = y[keep], choices[keep], groups[keep]
    return dict(
        eligible=len(y),
        correct=int((y == p).sum()),
        accuracy=float(accuracy_score(y, p)),
        family_accuracy=float(np.mean([(y[g == k] == p[g == k]).mean() for k in np.unique(g)])),
        macro_f1=float(f1_score(y, p, labels=[0, 1, 2], average="macro", zero_division=0)),
        confusion=confusion_matrix(y, p, labels=[0, 1, 2]).tolist(),
    )


def choice(scores, configs):
    return max(
        configs, key=lambda c: tuple(scores[c.key][s] for s in ("accuracy", "family_accuracy", "macro_f1"))
    )


def select_roles(scores, configs):
    return {
        role: choice(scores, [c for c in configs if cond(c)])
        for role, cond in {
            "selected": lambda c: True,
            "cluster": lambda c: c.view == "normalized" and c.k,
            "cluster_only": lambda c: c.view == "normalized" and c.mix == 1,
            "raw_cluster_only": lambda c: c.view == "raw" and c.mix == 1,
            "normalized_direct": lambda c: c.view == "normalized" and c.k == 0,
            "raw_direct": lambda c: c.view == "raw" and c.k == 0 and c.method != "majority",
            "majority": lambda c: c == Config("raw", "majority"),
            "paper_pwc": lambda c: c.method == "paper_pwc" and c.k == 0,
            "paper_ehm": lambda c: c.method == "paper_ehm" and c.k == 0,
            "paper_cluster": lambda c: c.space == "pca35",
        }.items()
    }


def cluster_info(group, names):
    if group is None:
        return []
    answer = []
    for i, center in enumerate(group.descriptive_centers):
        ix = np.argsort(-np.abs(center), kind="stable")[:3]
        prob = group.probabilities(np.array([i]))[0]
        answer.append(
            dict(
                cluster=i,
                training_formulas=int(group.sizes[i]),
                unique_winner_counts=group.counts[i].tolist(),
                winner=names[prob.argmax()],
                estimated_probabilities=prob.tolist(),
                largest_standardized_differences={group.coordinate_names[j]: float(center[j]) for j in ix},
            )
        )
    return answer


def fit_source(source):
    limit, names = PROFILES[source]
    dest = ROOT / source
    rows = read_table(dest / "development.csv.gz")
    features = feature_index(ROOT / "development_features.csv.gz")
    x = array([features[r["instance"]] for r in rows])
    groups = np.array([r["instance"].split("/")[0] for r in rows])
    folds = np.array([int(r["fold"]) for r in rows])
    wall, ans = runtimes(rows, names)
    y, times = winners(wall, ans, limit)
    configs = list(grid())
    oof = {c.key: np.zeros(len(rows), int) for c in configs}
    for f in np.unique(folds):
        val = folds == f
        heads, clusters = {}, {}
        if set(groups[val]) & set(groups[~val]):
            raise ValueError("group leaked into validation")
        for c in configs:
            model = make(c, x[~val], y[~val], times[~val], heads, clusters, limit)
            oof[c.key][val] = model.predict(x[val])[0].argmax(axis=1)
    scores = {c.key: classification(y, oof[c.key], groups) for c in configs}
    roles = select_roles(scores, configs)
    put_json(
        dest / "validation.json",
        dict(
            priority=["accuracy", "family_accuracy", "macro_f1"],
            roles={k: asdict(c) for k, c in roles.items()},
            scores=scores,
            eligible=int((y >= 0).sum()),
            ablations={role: scores[c.key] for role, c in roles.items()},
        ),
    )
    # Reuse fits shared by a champion and its ablations.
    heads, clusters = {}, {}
    by_config = {c: make(c, x, y, times, heads, clusters, limit) for c in dict.fromkeys(roles.values())}
    routes = {role: by_config[c] for role, c in roles.items()}
    old_cost = None if source in HIST else fit_cost(LEGACY, x[:, : len(FEATURES)], wall, ans, groups, limit)
    joblib.dump(
        dict(
            profile=source,
            solvers=names,
            limit_s=limit,
            routes=routes,
            normalized_solver_input=source == "local",
        ),
        dest / "model.joblib",
        compress=3,
    )
    put_json(
        dest / "clusters.json",
        {
            role: cluster_info(routes[role].clusters, names)
            for role in ("cluster", "cluster_only", "raw_cluster_only")
        },
    )
    print(source, {k: (c.key, round(scores[c.key]["accuracy"], 4)) for k, c in roles.items()}, flush=True)
    test = read_table(dest / "test_ids.csv.gz")
    table = feature_index((dest if source == "local" else ROOT) / "test_features.csv.gz")
    xt = array([table[r["instance"]] for r in test])
    used = np.zeros(len(xt), int)
    preds = {}
    for c, model in by_config.items():
        prob, cl = model.predict(xt)
        preds[c] = (prob.argmax(axis=1), used - 1 if cl is None else cl)
    latencies = {}
    for c in dict.fromkeys(roles[role] for role in TIMED):
        model = by_config[c]
        model.predict(xt[:1])
        latency = np.empty(len(xt))
        for i in range(len(xt)):
            start = perf_counter()
            prob, group = model.predict(xt[i : i + 1])
            latency[i] = perf_counter() - start
            if prob[0].argmax() != preds[c][0][i]:
                raise ValueError("batch and online decisions differ")
        latencies[c] = latency
    if source in HIST:
        prior = {
            r["instance"]: r["choice"] for r in read_table(PREVIOUS / source / "test_predictions.csv.gz")
        }
        old = [names.index(prior[r["instance"]]) for r in test]
    else:
        old = old_cost.costs(xt[:, : len(FEATURES)]).argmin(axis=1)
    fields = [
        "instance",
        "old_cost",
        *ROLES,
        *(k + "_cluster" for k in ("cluster", "cluster_only", "raw_cluster_only")),
        *(k + "_inference_s" for k in TIMED),
    ]
    with writer(dest / "test_predictions.csv.gz", fields) as out:
        for i, r in enumerate(test):
            row = dict(instance=r["instance"], old_cost=int(old[i]))
            row.update({role: int(preds[c][0][i]) for role, c in roles.items()})
            row.update(
                {
                    role + "_cluster": int(preds[roles[role]][1][i])
                    for role in ("cluster", "cluster_only", "raw_cluster_only")
                }
            )
            row.update({role + "_inference_s": latencies[roles[role]][i] for role in TIMED})
            out.writerow(row)


def matched_ablations(source):
    """Keep the chosen classifier and k fixed; refit without post-rewrite features or cluster votes."""
    limit, names = PROFILES[source]
    dest = ROOT / source
    rows = read_table(dest / "development.csv.gz")
    dev = feature_index(ROOT / "development_features.csv.gz")
    x = array([dev[r["instance"]] for r in rows])
    groups = np.array([r["instance"].split("/")[0] for r in rows])
    folds = np.array([int(r["fold"]) for r in rows])
    y, times = winners(*runtimes(rows, names), limit)
    ids = [r["instance"] for r in read_table(dest / "test_ids.csv.gz")]
    features = feature_index((dest if source == "local" else ROOT) / "test_features.csv.gz")
    xt = array([features[k] for k in ids])
    conf = Config(**json.loads((dest / "validation.json").read_text())["roles"]["cluster"])
    predictions, scores = {}, {}
    for role in ("without_normalization", "without_cluster"):
        if role == "without_normalization":
            # Make every pre/post difference zero in both fitting and predictive use.
            z = np.tile(x[:, : len(FEATURES)], (1, 2))
            zt = np.tile(xt[:, : len(FEATURES)], (1, 2))
            setting = conf
        else:
            z, zt = x, xt
            setting = Config(conf.view, conf.method)
        oof = np.zeros(len(x), int)
        for fold in np.unique(folds):
            train = folds != fold
            rule = make(setting, z[train], y[train], times[train], {}, {}, limit)
            oof[~train] = rule.predict(z[~train])[0].argmax(axis=1)
        scores[role] = classification(y, oof, groups)
        rule = make(setting, z, y, times, {}, {}, limit)
        predictions[role] = rule.predict(zt)[0].argmax(axis=1)
    with writer(dest / "ablation_predictions.csv.gz", ["instance", *predictions]) as out:
        for i, key in enumerate(ids):
            out.writerow(dict(instance=key, **{role: int(p[i]) for role, p in predictions.items()}))
    put_json(dest / "ablation_validation.json", scores)


def freeze():
    for source in PROFILES:
        matched_ablations(source)
    files = [
        ROOT / f
        for f in (
            "PROTOCOL.md",
            "development_features.csv.gz",
            "test_features.csv.gz",
            "isolation.json",
            "samples.json",
        )
    ]
    files.extend(ROOT / s / f for s in PROFILES for f in LOCKED)
    files.extend(
        ROOT / "local" / f
        for f in (
            "test_features.csv.gz",
            "upstream.csv.gz",
            "normalization.csv.gz",
            "development_runs.csv.gz",
            "development_runs_machine.json",
        )
    )
    if any(not p.is_file() for p in files):
        raise ValueError("incomplete study")
    put_json(ROOT / "freeze.json", {str(p.relative_to(ROOT)): digest(p) for p in files})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", nargs="+", choices=PROFILES, default=list(PROFILES))
    p.add_argument("--lock", action="store_true")
    p.add_argument("--lock-only", action="store_true", help="freeze completed independent per-source fits")
    a = p.parse_args()
    with threadpool_limits(limits=1):
        if not a.lock_only:
            for src in a.source:
                fit_source(src)
        if a.lock or a.lock_only:
            freeze()
