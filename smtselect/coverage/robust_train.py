"""Select one action on domain-balanced validation, never using test solves during fitting."""

import argparse
from itertools import product
from time import perf_counter
import joblib
import numpy as np
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from smtselect.data import DATASET, SOLVERS, SOLVERS_2026, digest
from smtselect.fastest.local import LOCAL
from smtselect.study.data import read_table, put_json, writer
from .algebra_data import DIR as ALG
from .algebra_train import source
from .features import ROOT
from .rewrite_data import DIR as PREVIOUS, COLUMNS
from .robust_data import DIR
from .robust_model import fit, quality
from .temporal import SIGNATURES

PROFILES = ("robust_local", "robust25", "robust26")


def matrix(rows):
    return np.array([[float(r[c]) for c in COLUMNS] for r in rows])


def cohorts(profile):
    if profile == "robust_local":
        rows = read_table(ALG / "development_features.csv.gz")
        old = read_table(ALG / "test_features.csv.gz")
        held = read_table(DIR / "new_features.csv.gz")
        # Log the actual extraction of the same bounded structure pass for previous cases,
        # avoiding charging the algebra-only expansions to this new policy.
        bounded = {
            r["instance"]: r
            for s in ("development", "test")
            for r in read_table(PREVIOUS / (s + "_features.csv.gz"))
        }

        def cost(r):
            norm = float(r["base_preparation_s"])
            if "preparation_s" in r:
                feature = float(r["preparation_s"])
            elif r["instance"] in bounded:
                feature = float(bounded[r["instance"]]["feature_s"])
            else:
                # Documented conservative replay for the supplementary panel.
                feature = float(r["feature_s"])
            return feature + norm, norm

        wall = source(PREVIOUS / "development_base_runs.csv.gz", rows)
        names = LOCAL
        limit = 5.0
    else:
        strict = profile == "robust25"
        base = ROOT / "official" / ("family25" if strict else "program26")
        sig = {r["instance"]: r for r in read_table(SIGNATURES)}
        test_names = [r["instance"] for r in read_table(base / "predictions.csv.gz")]
        seen = {sig[k]["normalized_sha256"] for k in test_names}
        rows = []
        for r in read_table(base / "development_ids.csv.gz"):
            k = r["instance"]
            h = sig[k]["normalized_sha256"]
            if h not in seen:
                rows.append(sig[k])
                seen.add(h)
        held = [sig[k] for k in test_names]
        old = []
        label = {r["instance"]: r for r in read_table(DATASET)}
        wall = np.array(
            [
                [
                    float(label[r["instance"]][s + "_wall_s"])
                    if label[r["instance"]][s + "_result"] in ("sat", "unsat")
                    else np.inf
                    for s in SOLVERS
                ]
                for r in rows
            ]
        )

        def cost(r):
            return float(r["feature_s"]), 0.0

        names = SOLVERS if strict else SOLVERS_2026
        limit = 1200.0

    def prep(side):
        return np.array([cost(r) for r in side])

    return (
        rows,
        held,
        old,
        matrix(rows),
        prep(rows),
        prep(held),
        np.array([r["instance"].split("/")[0] for r in rows]),
        wall,
        limit,
        names,
        cost,
    )


def trial(kind, power, dro, z, clock, families, t, limit, folds):
    union = (t <= limit).any(axis=1)
    fixed = t + clock[:, 1, None] <= limit
    good = t + clock[:, 0, None] <= limit
    choices = range(3) if kind == "fixed" else (0.0, 0.07, 0.20, 0.45)
    successes = {b: np.zeros(len(z), bool) for b in choices}
    for tr, va in folds:
        rule = fit(kind, power, dro, z[tr], good[tr], union[tr], families[tr])
        scores = rule.scores(z[va])
        for v, ok in successes.items():
            if kind == "fixed":
                ok[va] = fixed[va, v]
            else:
                s = scores.copy()
                s[:, rule.anchor] += v + 1.0e-9
                ok[va] = good[va, s.argmax(axis=1)]
    return {
        f"{kind}/{power:g}/{int(dro)}/{v:g}": dict(
            zip(("robust_coverage", "solved", "family_coverage"), quality(ok, union, families))
        )
        for v, ok in successes.items()
    }


def train(profile):
    rows, held, old, z, c, ct, g, w, limit, names, cost = cohorts(profile)
    folds = list(GroupKFold(4).split(z, groups=g))
    settings = [
        ("fixed", 0.0, False),
        *product(("groups", "extra", "forest"), (0.0, 0.5, 1.0), (False, True)),
    ]
    with joblib.parallel_config(backend="loky", inner_max_num_threads=1):
        blocks = joblib.Parallel(n_jobs=8)(
            joblib.delayed(trial)(k, p, d, z, c, g, w, limit, folds) for k, p, d in settings
        )
    scores = {k: v for block in blocks for k, v in block.items()}
    key = max(
        scores, key=lambda k: tuple(scores[k][v] for v in ("robust_coverage", "solved", "family_coverage"))
    )
    kind, power, dro, bias = key.split("/")
    union = (w <= limit).any(axis=1)
    rule = fit(kind, float(power), bool(int(dro)), z, w + c[:, 0, None] <= limit, union, g)
    if kind == "fixed":
        rule.anchor = int(bias)
    else:
        rule.bias = float(bias)
    d = DIR / profile
    d.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        dict(
            source=profile,
            solvers=names,
            limit_s=limit,
            normalized_solver_input=profile == "robust_local",
            robust=rule,
            name=key,
        ),
        d / "model.joblib",
        compress=3,
    )
    put_json(
        d / "validation.json",
        dict(selected=key, training=len(rows), training_union=int(union.sum()), scores=scores),
    )
    with writer(d / "training.csv.gz", ["instance", "family"]) as out:
        out.writerows(dict(instance=r["instance"], family=f) for r, f in zip(rows, g))
    files = ["training.csv.gz", "model.joblib", "validation.json", "predictions.csv.gz"]
    for items, fn, times in [(held, "predictions.csv.gz", ct), (old, "previous_predictions.csv.gz", None)]:
        if not items:
            continue
        if times is None:
            times = np.array([cost(r) for r in items])
            files.append(fn)
        inputs = matrix(items)
        with writer(d / fn, ["instance", "solver", "representation", "preparation_s", "inference_s"]) as out:
            for i, r in enumerate(items):
                start = perf_counter()
                j = rule.anchor if kind == "fixed" else int(rule.predict(inputs[i : i + 1])[0])
                elapsed = perf_counter() - start
                out.writerow(
                    dict(
                        instance=r["instance"],
                        solver=names[j],
                        representation="base",
                        preparation_s=times[i, int(kind == "fixed")],
                        inference_s=elapsed,
                    )
                )
    put_json(d / "freeze.json", {f: digest(d / f) for f in files})
    print(profile, key, scores[key], len(held), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", choices=PROFILES, required=True)
    with threadpool_limits(1):
        train(p.parse_args().source)
