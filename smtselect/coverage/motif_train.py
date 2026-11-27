"""Group-validation, decision locking, and separate grading for the graph-based routes."""

import argparse
import json
from itertools import product
from time import perf_counter

import joblib
import numpy as np
from joblib import Parallel, delayed
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from smtselect.data import SOLVERS, SOLVERS_2026, digest
from smtselect.study.data import read_table, put_json, writer
from .motifs import DIR
from .motif_data import collect, evaluation
from .motif_model import fit
from .score import outcome


def validation(kind, aux, d, folds):
    biases = (0.0,) if kind == "fixed" else (0.0, 0.05, 0.15, 0.35)
    scores = {b: np.zeros(len(d.keys), bool) for b in biases}
    for tr, va in folds:
        tr = tr if aux else tr[d.primary[tr]]
        anchor = int(d.targets[tr[d.primary[tr]]].sum(axis=0).argmax())
        rule = fit(kind, d.z[tr], d.targets[tr], d.groups[tr], np.where(d.primary[tr], 1.0, 0.6), anchor)
        margins = rule.scores(d.z[va])
        for b in scores:
            s = margins.copy()
            s[:, anchor] += b + 1e-8
            scores[b][va] = d.targets[va, s.argmax(axis=1)].astype(bool)
    valid = d.primary & (d.targets.max(axis=1) > 0)
    stats = {}
    for b, ok in scores.items():
        by_group = [float(ok[(d.groups == g) & valid].mean()) for g in np.unique(d.groups[valid])]
        key = f"{kind}/history{int(aux)}/bias{b:g}"
        stats[key] = {"out_of_fold_solved": int(ok.sum()), "macro_coverage": float(np.mean(by_group))}
    return stats


def train(profile, workers):
    d = collect(profile)
    dest = DIR / profile
    dest.mkdir(parents=True, exist_ok=True)
    primary = np.flatnonzero(d.primary)
    folds = []
    for _, v in GroupKFold(4).split(primary, groups=d.groups[primary]):
        va = primary[v]
        tr = np.flatnonzero(~np.isin(d.groups, np.unique(d.groups[va])))
        folds.append((tr, va))
    kinds = ("neighbors", "ridge", "extra", "boost", "blend")
    if profile == "rolling26":
        kinds += ("forest",)
    options = [("fixed", False), *product(kinds, (False, True))]
    # Each worker fits an independent candidate with one BLAS thread. No test outcomes enter fitting.
    with joblib.parallel_config(backend="loky", inner_max_num_threads=1):
        results = Parallel(n_jobs=workers)(delayed(validation)(kind, aux, d, folds) for kind, aux in options)
    scores = {k: v for result in results for k, v in result.items()}
    key = max(scores, key=lambda k: (scores[k]["out_of_fold_solved"], scores[k]["macro_coverage"]))
    kind, use, b = key.split("/")
    tr = np.arange(len(d.keys)) if use == "history1" else primary
    anchor = int(d.targets[primary].sum(axis=0).argmax())
    rule = fit(kind, d.z[tr], d.targets[tr], d.groups[tr], np.where(d.primary[tr], 1.0, 0.6), anchor)
    rule.bias = float(b.removeprefix("bias"))
    names = SOLVERS if profile == "graph25" else SOLVERS_2026
    joblib.dump(
        dict(
            source=profile,
            solvers=names,
            limit_s=1200.0,
            normalized_solver_input=False,
            motif_rule=rule,
            name=key,
        ),
        dest / "model.joblib",
        compress=3,
    )
    put_json(
        dest / "validation.json",
        dict(
            selected=key,
            primary=len(primary),
            eligible_history=len(d.keys) - len(primary),
            training_union=int(d.targets[primary].any(axis=1).sum()),
            scores=scores,
        ),
    )
    cols = ("instance", "formula_sha256", "normalized_sha256", "structure_sha256", "motif_sha256")
    with writer(dest / "training.csv.gz", [*cols, "group", "labels", "used_in_final_model"]) as out:
        included = set(tr.tolist())
        for i, (k, g, n) in enumerate(zip(d.keys, d.groups, d.sources)):
            out.writerow(
                dict(zip(cols, d.meta[k])) | dict(group=g, labels=n, used_in_final_model=int(i in included))
            )
    with writer(dest / "predictions.csv.gz", [*cols, "solver", "preparation_s", "inference_s"]) as out:
        for k, z, t in zip(d.held, d.held_z, d.held_overhead):
            start = perf_counter()
            j = int(rule.predict(z[None, :])[0])
            dt = perf_counter() - start
            out.writerow(
                dict(zip(cols, d.meta[k]))
                | dict(solver=names[j], preparation_s=t if kind != "fixed" else 0.0, inference_s=dt)
            )
    put_json(
        dest / "freeze.json",
        {
            f: digest(dest / f)
            for f in ("model.joblib", "validation.json", "training.csv.gz", "predictions.csv.gz")
        },
    )
    print(profile, key, scores[key], flush=True)


def score(profile):
    dest = DIR / profile
    if any(digest(dest / f) != h for f, h in json.loads((dest / "freeze.json").read_text()).items()):
        raise ValueError("saved graph model or choices differ")
    pred = read_table(dest / "predictions.csv.gz")
    keys = [r["instance"] for r in pred]
    wall, ans, names = evaluation(profile, keys)
    choices = np.array([names.index(r["solver"]) for r in pred])
    overhead = np.array([float(r["preparation_s"]) + float(r["inference_s"]) for r in pred])
    valid = ans & (wall <= 1200.0)
    union = valid.any(axis=1)
    idx = np.arange(len(keys))
    ok = ans[idx, choices] & (wall[idx, choices] + overhead <= 1200.0)
    best = int(valid.sum(axis=0).argmax())
    family = np.array([k.split("/")[0] for k in keys])
    stats = dict(
        total=len(keys),
        selector=outcome(ok, union),
        best_fixed=names[best],
        fixed={s: outcome(valid[:, j], union) for j, s in enumerate(names)},
        gained_over_best_fixed=int((ok & ~valid[:, best]).sum()),
        lost_to_best_fixed=int((~ok & valid[:, best]).sum()),
        family={g: outcome(ok[family == g], union[family == g]) for g in np.unique(family)},
    )
    with writer(
        dest / "outcomes.csv.gz", ["instance", "solver", "solved", "in_union", "solving_candidates"]
    ) as out:
        for i, k in enumerate(keys):
            out.writerow(
                dict(
                    instance=k,
                    solver=names[choices[i]],
                    solved=int(ok[i]),
                    in_union=int(union[i]),
                    solving_candidates="|".join(s for j, s in enumerate(names) if valid[i, j]),
                )
            )
    put_json(dest / "results.json", stats)
    print(
        profile,
        stats["selector"],
        names[best],
        stats["gained_over_best_fixed"],
        stats["lost_to_best_fixed"],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("fit", "score"))
    p.add_argument("--source", choices=("graph25", "graph26", "rolling26"), required=True)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    with threadpool_limits(1):
        if a.stage == "fit":
            train(a.source, a.workers)
        else:
            score(a.source)
