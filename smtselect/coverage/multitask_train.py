"""Train multilabel neural routing on development folds and lock decisions before grading."""

import argparse
import json
from time import perf_counter
import joblib
import numpy as np
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from smtselect.data import DATASET, DATASET_2026, SOLVERS, SOLVERS_2026, digest
from smtselect.features import FEATURES
from smtselect.study.data import put_json, read_table, writer
from .features import ROOT
from .motifs import DIR as GRAPH
from .motif_data import evaluation
from .multitask import fit, encode
from .rewrite_data import COLUMNS
from .temporal import SIGNATURES, origin
from .score import outcome

DIR = ROOT / "multitask"
PROFILES = {"neural25": "family25", "neural26": "temporal26", "neural_program26": "program26"}


def dataset(profile):
    base = ROOT / "official" / PROFILES[profile]
    historical = {r["instance"]: r for r in read_table(DATASET)}
    current = historical if profile == "neural25" else {r["instance"]: r for r in read_table(DATASET_2026)}
    signatures = {r["instance"]: r for r in read_table(SIGNATURES)}
    records = read_table(GRAPH / "manifest.csv.gz")
    index = {r["instance"]: i for i, r in enumerate(records)}
    motifs = np.load(GRAPH / "counts.npz")["counts"]
    test = [r["instance"] for r in read_table(base / "predictions.csv.gz")]

    def contents(k):
        return signatures[k]["normalized_sha256"], records[index[k]]["motif_sha256"]

    excluded = [set() for _ in range(2)]
    for k in test:
        for s, v in zip(excluded, contents(k)):
            s.add(v)
    train = []
    for r in read_table(base / "development_ids.csv.gz"):
        k = r["instance"]
        identity = contents(k)
        if any(v in s for s, v in zip(excluded, identity)):
            continue
        train.append(k)
        for s, v in zip(excluded, identity):
            s.add(v)

    def matrix(ids, source):
        raw = np.array([[float(source[k][c]) for c in FEATURES] for k in ids])
        theory = np.array([[float(signatures[k][c]) for c in COLUMNS] for k in ids])
        clock = np.array(
            [
                float(source[k]["feature_s"])
                + float(signatures[k]["feature_s"])
                + float(records[index[k]]["feature_s"])
                for k in ids
            ]
        )
        return encode(raw, theory, motifs[[index[k] for k in ids]]), clock

    z, clock = matrix(train, historical)
    test_z, test_clock = matrix(test, current)
    group = np.array([k.split("/")[0] if profile == "neural25" else origin(k) for k in train])
    wall = np.array([[float(historical[k][s + "_wall_s"]) for s in SOLVERS] for k in train])
    status = np.array([[historical[k][s + "_result"] for s in SOLVERS] for k in train])
    answered = np.isin(status, ["sat", "unsat"])
    pos = (status == "sat").any(axis=1)
    neg = (status == "unsat").any(axis=1)
    if np.any(pos & neg):
        raise ValueError("conflicting development answers")
    answer = np.where(pos, 1.0, np.where(neg, 0.0, -1.0)).astype(np.float32)
    return train, test, group, z, clock, wall, answered, answer, test_z, test_clock


def validate(tr, va, z, w, a, c, truth, groups):
    router = fit(z[tr], w[tr], a[tr], c[tr], truth[tr], groups[tr])
    scores = router.components(z[va])
    outputs = {"fixed/0": np.full(len(va), router.anchor)}
    for mode, scores_ in scores.items():
        for bias in (0.0, 0.05, 0.15, 0.3):
            adjusted = scores_.copy()
            adjusted[:, router.anchor] += bias + 1e-8
            outputs[f"{mode}/{bias:g}"] = adjusted.argmax(axis=1)
    return va, outputs


def train(profile):
    names, test, groups, z, c, w, a, truth, zt, tc = dataset(profile)
    with joblib.parallel_config(backend="loky", inner_max_num_threads=1):
        folds = joblib.Parallel(n_jobs=4)(
            joblib.delayed(validate)(tr, va, z, w, a, c, truth, groups)
            for tr, va in GroupKFold(4).split(z, groups=groups)
        )
    union = (a & (w <= 1200.0)).any(axis=1)
    validation = {}
    for key in folds[0][1]:
        solved = np.zeros(len(z), bool)
        for va, choices in folds:
            p = choices[key]
            solved[va] = a[va, p] & (w[va, p] + (0.0 if key == "fixed/0" else c[va]) <= 1200.0)
        rates = [
            solved[groups == g].sum() / union[groups == g].sum()
            for g in np.unique(groups)
            if union[groups == g].any()
        ]
        validation[key] = dict(solved=int(solved.sum()), group_coverage=float(np.mean(rates)))
    key = max(validation, key=lambda k: (validation[k]["solved"], validation[k]["group_coverage"]))
    router = fit(z, w, a, c, truth, groups)
    mode, bias = key.split("/")
    router.mode, router.bias = mode, float(bias)
    dest = DIR / profile
    dest.mkdir(parents=True, exist_ok=True)
    solvers = SOLVERS if profile == "neural25" else SOLVERS_2026
    joblib.dump(
        dict(
            source=profile,
            solvers=solvers,
            limit_s=1200.0,
            normalized_solver_input=False,
            neural=router,
            name=key,
        ),
        dest / "model.joblib",
        compress=3,
    )
    put_json(
        dest / "validation.json",
        dict(training=len(names), union=int(union.sum()), scores=validation, selected=key),
    )
    with writer(dest / "training.csv.gz", ["instance", "group"]) as out:
        out.writerows(dict(instance=k, group=g) for k, g in zip(names, groups))
    with writer(dest / "predictions.csv.gz", ["instance", "solver", "preparation_s", "inference_s"]) as out:
        for i, k in enumerate(test):
            start = perf_counter()
            j = int(router.predict(zt[i : i + 1])[0])
            elapsed = perf_counter() - start
            out.writerow(
                dict(
                    instance=k,
                    solver=solvers[j],
                    preparation_s=tc[i] if mode != "fixed" else 0.0,
                    inference_s=elapsed,
                )
            )
    put_json(
        dest / "freeze.json",
        {
            f: digest(dest / f)
            for f in ("model.joblib", "validation.json", "training.csv.gz", "predictions.csv.gz")
        },
    )
    print(profile, key, validation[key], flush=True)


def score(profile):
    d = DIR / profile
    if any(digest(d / f) != h for f, h in json.loads((d / "freeze.json").read_text()).items()):
        raise ValueError("frozen choices were changed")
    rows = read_table(d / "predictions.csv.gz")
    names = [r["instance"] for r in rows]
    wall, ans, solvers = evaluation("graph25" if profile == "neural25" else "graph26", names)
    valid = ans & (wall <= 1200.0)
    union = valid.any(axis=1)
    p = np.array([solvers.index(r["solver"]) for r in rows])
    ix = np.arange(len(p))
    cost = np.array([float(r["preparation_s"]) + float(r["inference_s"]) for r in rows])
    ok = ans[ix, p] & (wall[ix, p] + cost <= 1200.0)
    best = int(valid.sum(axis=0).argmax())
    doc = dict(
        total=len(rows),
        selector=outcome(ok, union),
        best_fixed=solvers[best],
        fixed={s: outcome(valid[:, j], union) for j, s in enumerate(solvers)},
        gained_over_best_fixed=int((ok & ~valid[:, best]).sum()),
        lost_to_best_fixed=int((~ok & valid[:, best]).sum()),
    )
    put_json(d / "results.json", doc)
    print(profile, doc["selector"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("fit", "score"))
    p.add_argument("--source", choices=PROFILES, required=True)
    args = p.parse_args()
    with threadpool_limits(1):
        (train if args.stage == "fit" else score)(args.source)
