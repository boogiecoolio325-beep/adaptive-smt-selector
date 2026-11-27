"""Fit and select using development folds, then lock predictions made from formula features alone."""
import argparse
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from joblib import Parallel, delayed, parallel_config
from threadpoolctl import threadpool_limits

from smtselect.data import digest
from smtselect.features import FEATURES
from .data import META, ROOT, SOURCES, VALID, label_fields, put_json, read_table, writer
from .models import Blend, CANDIDATES, LEGACY, Shrunk, family_weights, fit
from .replay import criterion, prefix_grid, replay, summary
from .schedule import learn

LOCKED_FILES = ("development.csv.gz", "test_features.csv.gz", "validation.json",
                "oof_predictions.csv.gz", "model.joblib", "test_predictions.csv.gz")


def matrix(rows):
    return np.array([[float(r[k]) for k in FEATURES] for r in rows])


def runtimes(rows, solvers):
    return (np.array([[float(r[f"{s}_wall_s"]) for s in solvers] for r in rows]),
            np.array([[r[f"{s}_result"] in VALID for s in solvers] for r in rows]))


def validate(conf, x, wall, accepted, groups, folds, limit):
    oof = np.zeros_like(wall)
    prior = np.zeros_like(wall)
    latency = np.zeros(len(x))
    for fold in np.unique(folds):
        keep = folds != fold
        val = ~keep
        model = fit(conf, x[keep], wall[keep], accepted[keep], groups[keep], limit)
        xv = x[val]
        oof[val] = model.costs(xv)
        prior[val] = model.prior * (2 * limit)
        # Warm single-input inference is the deployment entry point. Use the median in this fold.
        samples = []
        for i in np.linspace(0, len(xv) - 1, min(12, len(xv)), dtype=int):
            start = perf_counter()
            model.costs(xv[i:i + 1])
            samples.append(perf_counter() - start)
        latency[val] = np.median(samples)
    return conf.name, oof, latency, prior


def schedule(wall, accepted, choices, overhead, limit, weights):
    result = None
    for j, main in enumerate(choices):
        for prefix in prefix_grid(limit):
            score = summary(replay(wall, accepted, main, overhead, limit, prefix), weights)
            # Equal results prefer fewer active stages; fixed-main duplicates are skipped.
            if np.isscalar(main) and any(s == main for s, _ in prefix):
                continue
            key = (*criterion(score), len(prefix), j, prefix)
            if result is None or key < result[0]:
                result = key, j, prefix, score
    _, j, prefix, score = result
    return j, prefix, score


def freeze(source, directory, jobs):
    limit, solvers = SOURCES[source]
    dest = directory / source
    rows = read_table(dest / "development.csv.gz")
    if set(rows[0]) != set([*META, "fold", *label_fields(solvers)]):
        raise ValueError("unexpected development schema")
    x = matrix(rows)
    wall, accepted = runtimes(rows, solvers)
    groups = np.array([r["family"] for r in rows])
    folds = np.array([int(r["fold"]) for r in rows])
    if len(set(folds)) != 4 or any(len(set(folds[groups == g])) != 1 for g in set(groups)):
        raise ValueError("development folds must hold out entire families")
    overhead = np.array([float(r["feature_s"]) for r in rows])
    weights = family_weights(groups, .5)
    configs = {c.name: c for c in [LEGACY, *CANDIDATES]}
    with parallel_config(backend="loky", inner_max_num_threads=1):
        vals = Parallel(n_jobs=jobs)(delayed(validate)(c, x, wall, accepted, groups, folds, limit)
                                     for c in configs.values())
    predictions = {}
    variants = {}
    for n, pred, lat, prior in vals:
        predictions[n] = pred, lat
        variants[n] = n, 0.
        if n == LEGACY.name or configs[n].method.startswith("policy"):
            continue
        for fraction in (.35, .7, .9):
            key = f"{n}-prior{fraction:g}"
            predictions[key] = (1 - fraction) * pred + fraction * prior, lat
            variants[key] = n, fraction
    scores = {name: summary(replay(wall, accepted, pred.argmin(axis=1), overhead + lat, limit), weights)
              for name, (pred, lat) in predictions.items()}
    ranks = sorted((n for n in variants if n != LEGACY.name), key=lambda k: criterion(scores[k]))
    members = [ranks[0]]
    a, b = [predictions[n] for n in ranks[:2]]
    blend_name = " + ".join(ranks[:2])
    blended, blend_lat = (a[0] + b[0]) / 2, a[1] + b[1]
    predictions[blend_name] = blended, blend_lat
    scores[blend_name] = summary(replay(wall, accepted, blended.argmin(axis=1), overhead + blend_lat, limit), weights)
    if criterion(scores[blend_name]) < criterion(scores[members[0]]):
        members = ranks[:2]
    name = " + ".join(members)
    oof, latency = predictions[name]
    choices = oof.argmin(axis=1)
    _, prefix, sched_score = schedule(wall, accepted, [choices], overhead + latency, limit, weights)
    static_main, static_prefix, static_score = schedule(wall, accepted, list(range(len(solvers))), 0., limit, weights)
    joint, joint_name, joint_scores = learn(x, wall, accepted, groups, folds, overhead, latency, limit)
    use_joint = criterion(joint_scores[joint_name]) < criterion(sched_score)
    fixed = {s: summary(replay(wall, accepted, i, 0., limit), weights) for i, s in enumerate(solvers)}
    best_fixed = min(fixed, key=lambda k: criterion(fixed[k]))
    put_json(dest / "validation.json", dict(
        source=source, limit_s=limit, candidates=[asdict(c) for c in configs.values()],
        scores=scores, fixed=fixed, development_best_fixed=best_fixed,
        chosen=name, components=members, adaptive_prefix=prefix, adaptive_score=sched_score,
        joint_name=joint_name, joint_scores=joint_scores, schedule_method="joint" if use_joint else "single_with_probes",
        static_main=static_main, static_prefix=static_prefix, static_score=static_score,
        number_of_development_rows=len(rows), fold_sizes={str(f): int((folds == f).sum()) for f in sorted(set(folds))}))
    with writer(dest / "oof_predictions.csv.gz", ["instance", "fold", *predictions]) as dst:
        for i, row in enumerate(rows):
            dst.writerow(dict(instance=row["instance"], fold=folds[i],
                              **{n: solvers[p[i].argmin()] for n, (p, _) in predictions.items()}))
    print(f"{source} | OOF single: {name} | adaptive prefix: {prefix} | static: {static_prefix} -> {solvers[static_main]}", flush=True)
    models = []
    for n in members:
        base, fraction = variants[n]
        fitted = fit(configs[base], x, wall, accepted, groups, limit)
        models.append(Shrunk(fitted, fraction) if fraction else fitted)
    model = models[0] if len(models) == 1 else Blend(models)
    legacy = fit(LEGACY, x, wall, accepted, groups, limit)
    joblib.dump(dict(format=1, solvers=solvers, limit_s=limit, model=model, prefix=prefix, probe=None,
                     schedule_model=joint, use_joint=use_joint),
                dest / "model.joblib", compress=3)
    test = read_table(dest / "test_features.csv.gz")
    if set(test[0]) != set(META) or {r["family"] for r in test} & set(groups):
        raise ValueError("test table must be label-free and family-disjoint")
    xt = matrix(test)
    for m in [model, legacy]:
        m.costs(xt[:1])
    joint.choose(xt[:1])
    fields = ["instance", "choice", "inference_s", "legacy_choice", "legacy_inference_s", "joint_action", "joint_inference_s"]
    with writer(dest / "test_predictions.csv.gz", fields) as dst:
        for i, row in enumerate(test):
            one = xt[i:i + 1]
            start = perf_counter()
            choice = int(model.costs(one)[0].argmin())
            middle = perf_counter()
            legacy_choice = int(legacy.costs(one)[0].argmin())
            end = perf_counter()
            action = int(joint.choose(one)[0])
            joint_end = perf_counter()
            dst.writerow(dict(instance=row["instance"], choice=solvers[choice],
                              inference_s=middle-start, legacy_choice=solvers[legacy_choice],
                              legacy_inference_s=end-middle, joint_action=action, joint_inference_s=joint_end-end))
    put_json(dest / "freeze.json", {n: digest(dest / n) for n in LOCKED_FILES})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--source", choices=SOURCES, nargs="+", default=list(SOURCES))
    args = p.parse_args()
    with threadpool_limits(limits=1):
        for src in args.source:
            freeze(src, args.output, args.jobs)
