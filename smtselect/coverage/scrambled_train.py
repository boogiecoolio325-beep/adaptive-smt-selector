"""Learn from reconstructed competition inputs with the original public train/test roles."""

import argparse
import json
from itertools import product
from time import perf_counter
import joblib
import numpy as np
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from smtselect.data import DATASET, SOLVERS, SOLVERS_2026, digest
from smtselect.features import FEATURES
from smtselect.study.data import read_table, put_json, writer
from .features import ROOT
from .official_model import fit, transform
from .motif_data import evaluation
from .scrambled import DIR, POSITIONS, design
from .score import outcome
from .temporal import origin

PROFILES = {"order25": "family25", "order26": "temporal26", "order_program26": "program26"}


def arrays(profile):
    reference = ROOT / "official" / PROFILES[profile]
    current = 2025 if profile == "order25" else 2026
    old = {r["instance"]: r for r in read_table(DIR / "features_2025.csv.gz")}
    new = old if current == 2025 else {r["instance"]: r for r in read_table(DIR / "features_2026.csv.gz")}
    labels = {r["instance"]: r for r in read_table(DATASET)}
    held = [r["instance"] for r in read_table(reference / "predictions.csv.gz")]
    seen = {new[k]["scrambled_sha256"] for k in held}
    train = []
    for r in read_table(reference / "development_ids.csv.gz"):
        k = r["instance"]
        sha = old[k]["scrambled_sha256"]
        if sha not in seen:
            train.append(k)
            seen.add(sha)
    group = np.array([k.split("/")[0] if current == 2025 else origin(k) for k in train])

    def matrix(keys, entries):
        raw = np.array([[float(entries[k][c]) for c in FEATURES] for k in keys])
        pos = np.array([[float(entries[k][c]) for c in POSITIONS] for k in keys])
        return {"plain": transform(raw), "position": design(raw, pos)}, np.array(
            [float(entries[k]["feature_s"]) for k in keys]
        )

    z, c = matrix(train, old)
    zt, ct = matrix(held, new)
    w = np.array([[float(labels[k][s + "_wall_s"]) for s in SOLVERS] for k in train])
    a = np.array([[labels[k][s + "_result"] in ("sat", "unsat") for s in SOLVERS] for k in train])
    return train, held, group, z, c, w, a, zt, ct


def candidate(option, z, w, a, c, g, folds):
    kind, view, target = option
    biases = (0.0,) if kind == "fixed" else (0.0, 0.05, 0.15, 0.35)
    ok = {b: np.zeros(len(g), bool) for b in biases}
    x = z[view]
    for tr, va in folds:
        rule = fit(kind, target, False, x[tr], w[tr], a[tr], c[tr], g[tr])
        if kind == "fixed":
            p = rule.anchor
            ok[0.0][va] = a[va, p] & (w[va, p] <= 1200.0)
        else:
            s = rule.model.predict(x[va])
            for b in biases:
                adv = s.copy()
                adv[:, rule.anchor] += b + 1.0e-10
                p = adv.argmax(axis=1)
                ok[b][va] = a[va, p] & (w[va, p] + c[va] <= 1200.0)
    union = (a & (w <= 1200.0)).any(axis=1)
    return {
        f"{kind}/{view}/{target}/{b:g}": dict(
            solved=int(hit.sum()),
            macro=float(
                np.mean(
                    [hit[g == v].sum() / union[g == v].sum() for v in np.unique(g) if union[g == v].any()]
                )
            ),
        )
        for b, hit in ok.items()
    }


def train(profile):
    keys, held, g, z, c, w, a, zt, ct = arrays(profile)
    folds = list(GroupKFold(4).split(g, groups=g))
    settings = [
        ("fixed", "plain", "absolute"),
        *product(
            ("tree", "forest", "extra", "boost", "mlp"), ("plain", "position"), ("contrast", "absolute")
        ),
    ]
    with joblib.parallel_config(backend="loky", inner_max_num_threads=1):
        parts = joblib.Parallel(n_jobs=8)(
            joblib.delayed(candidate)(o, z, w, a, c, g, folds) for o in settings
        )
    results = {k: r for block in parts for k, r in block.items()}
    key = max(results, key=lambda k: (results[k]["solved"], results[k]["macro"]))
    kind, view, target, bias = key.split("/")
    rule = fit(kind, target, False, z[view], w, a, c, g)
    rule.bias = float(bias)
    solvers = SOLVERS if profile == "order25" else SOLVERS_2026
    d = DIR / profile
    d.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        dict(
            source=profile,
            solvers=solvers,
            limit_s=1200.0,
            normalized_solver_input=False,
            ordered=rule,
            view=view,
            name=key,
        ),
        d / "model.joblib",
        compress=3,
    )
    put_json(
        d / "validation.json",
        dict(
            selected=key,
            scores=results,
            training=len(keys),
            training_union=int((a & (w <= 1200.0)).any(axis=1).sum()),
        ),
    )
    with writer(d / "training.csv.gz", ["instance", "group"]) as out:
        out.writerows(dict(instance=k, group=group) for k, group in zip(keys, g))
    with writer(d / "predictions.csv.gz", ["instance", "solver", "preparation_s", "inference_s"]) as out:
        for i, k in enumerate(held):
            start = perf_counter()
            p = int(rule.predict(zt[view][i : i + 1])[0])
            elapsed = perf_counter() - start
            out.writerow(
                dict(
                    instance=k,
                    solver=solvers[p],
                    preparation_s=ct[i] if kind != "fixed" else 0.0,
                    inference_s=elapsed,
                )
            )
    put_json(
        d / "freeze.json",
        {
            f: digest(d / f)
            for f in ("model.joblib", "training.csv.gz", "predictions.csv.gz", "validation.json")
        },
    )
    print(profile, key, results[key], flush=True)


def score(profile):
    d = DIR / profile
    if any(digest(d / f) != h for f, h in json.loads((d / "freeze.json").read_text()).items()):
        raise ValueError("frozen choice file changed")
    rows = read_table(d / "predictions.csv.gz")
    keys = [r["instance"] for r in rows]
    wall, ans, names = evaluation("graph25" if profile == "order25" else "graph26", keys)
    valid = ans & (wall <= 1200.0)
    union = valid.any(axis=1)
    ix = np.arange(len(rows))
    p = np.array([names.index(r["solver"]) for r in rows])
    cost = np.array([float(r["preparation_s"]) + float(r["inference_s"]) for r in rows])
    ok = ans[ix, p] & (wall[ix, p] + cost <= 1200.0)
    best = int(valid.sum(axis=0).argmax())
    doc = dict(
        total=len(rows),
        selector=outcome(ok, union),
        best_fixed=names[best],
        fixed={n: outcome(valid[:, j], union) for j, n in enumerate(names)},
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
