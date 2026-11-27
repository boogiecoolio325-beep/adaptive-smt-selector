"""Select one coverage rule on family-held-out development folds and freeze its choices."""

import argparse
from time import perf_counter

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from smtselect.data import digest
from smtselect.study.data import put_json, writer
from .data import ROOT, SOURCES, LOCAL_PROFILES, load
from .model import fit, settings

BIASES = (0.0, 0.15, 0.35, 0.65)


def design(data, view):
    return data.xs["surface" if view == "fixed" else view]


def latency(rule, z):
    rule.predict(z[:1])
    elapsed = []
    for i in range(min(5, len(z))):
        start = perf_counter()
        rule.predict(z[i : i + 1])
        elapsed.append(perf_counter() - start)
    return float(np.median(elapsed))


def score_choices(main, pred, overhead):
    idx = np.arange(len(main.ids))
    ok = main.answered[idx, pred] & (main.wall[idx, pred] + overhead <= main.limit)
    upper = (main.answered & (main.wall <= main.limit)).any(axis=1)
    family = []
    for g in np.unique(main.groups):
        mask = main.groups == g
        if upper[mask].any():
            family.append(float(ok[mask].sum() / upper[mask].sum()))
    return dict(solved=int(ok.sum()), union=int(upper.sum()), mean_family_coverage=float(np.mean(family)))


def fit_source(source):
    main = load(source, True)
    aux = [load(s, True) for s in SOURCES if s != source]
    dest = ROOT / source
    dest.mkdir(exist_ok=True, parents=True)
    cv = {}
    best = None
    for conf in settings():
        view = conf.view
        decisions = {b: np.zeros(len(main.ids), int) for b in ((0.0,) if view == "fixed" else BIASES)}
        overhead = main.costs[view].copy()
        for tr, va in main.folds():
            allowed = set(main.groups[tr])
            if allowed & set(main.groups[va]):
                raise ValueError("validation family leaked into training")
            rule = fit(conf, main, tr, aux, allowed)
            z = design(main, view)[va]
            p = rule.values(z)
            if view != "fixed":
                overhead[va] += latency(rule, z)
            for b, pred in decisions.items():
                p[:, rule.anchor] += b
                pred[va] = p.argmax(axis=1)
                p[:, rule.anchor] -= b
        for b, pred in decisions.items():
            stats = score_choices(main, pred, overhead)
            key = f"{conf.key}/anchor{b:g}"
            cv[key] = stats
            rank = (stats["solved"], stats["mean_family_coverage"])
            if best is None or rank > best[0]:
                best = (rank, conf, b, key)
    _, conf, b, key = best
    idx = np.arange(len(main.ids))
    model = fit(conf, main, idx, aux, set(main.groups))
    model.bias = b
    put_json(
        dest / "validation.json",
        dict(
            selected=key,
            development=len(idx),
            folds={g: i for i, (_, va) in enumerate(main.folds()) for g in np.unique(main.groups[va])},
            scores=cv,
        ),
    )
    print(source, key, cv[key], flush=True)
    joblib.dump(
        dict(
            source=source,
            solvers=SOURCES[source][1],
            limit_s=main.limit,
            rule=model,
            normalized_solver_input=source in LOCAL_PROFILES,
        ),
        dest / "model.joblib",
        compress=3,
    )
    test = load(source, False)
    if set(test.groups) & set(main.groups) or set(test.ids) & set(main.ids):
        raise ValueError("heldout population overlaps supervised input")
    z = design(test, conf.view)
    fixed_view = conf.view == "fixed"
    with writer(
        dest / "predictions.csv.gz",
        ["instance", "solver", "index", "preparation_s", "inference_s", "fixed_preparation_s"],
    ) as w:
        for i, k in enumerate(test.ids):
            start = perf_counter()
            selected = int(model.anchor if fixed_view else model.predict(z[i : i + 1])[0])
            elapsed = perf_counter() - start
            w.writerow(
                dict(
                    instance=k,
                    solver=SOURCES[source][1][selected],
                    index=selected,
                    preparation_s=float(test.costs[conf.view][i]),
                    inference_s=elapsed,
                    fixed_preparation_s=float(test.costs["fixed"][i]),
                )
            )
    put_json(
        dest / "freeze.json",
        {p: digest(dest / p) for p in ("model.joblib", "validation.json", "predictions.csv.gz")},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", nargs="+", choices=SOURCES, default=list(SOURCES))
    args = p.parse_args()
    with threadpool_limits(limits=1):
        for s in args.source:
            fit_source(s)
