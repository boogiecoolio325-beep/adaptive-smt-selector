"""Select a solver and representation by family-held-out recovery of the original three-way union."""

import argparse
from time import perf_counter

import joblib
import numpy as np
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from smtselect.data import digest
from smtselect.fastest.local import LOCAL, LIMIT
from smtselect.fastest.profiles import collapse_local
from smtselect.study.data import put_json, read_table, writer
from .algebra_data import DIR, COLUMNS, PREVIOUS
from .algebra_model import fit


def source(path, rows):
    table = collapse_local(path)
    return np.array(
        [
            [
                t if s in ("sat", "unsat") else np.inf
                for s, t in (table[r["instance"]][name] for name in LOCAL)
            ]
            for r in rows
        ]
    )


def features(rows):
    return np.array([[float(r[c]) for c in COLUMNS] for r in rows])


def overhead(rows):
    elim = np.array([float(r["feature_s"]) + float(r["stage_s"]) for r in rows])
    base = np.array([float(r["base_preparation_s"]) for r in rows])
    both = np.array([float(r["feature_s"]) for r in rows]) + base
    return np.column_stack([both] * 3 + [elim] * 3), np.column_stack([base] * 3 + [elim] * 3)


def train():
    rows = read_table(DIR / "development_features.csv.gz")
    held = read_table(DIR / "test_features.csv.gz")
    z, zt = features(rows), features(held)
    t = np.column_stack(
        (
            source(PREVIOUS / "development_base_runs.csv.gz", rows),
            source(DIR / "development_eliminated_runs.csv.gz", rows),
        )
    )
    clock, fixed_clock = overhead(rows)
    union = np.isfinite(t[:, :3]).any(axis=1)
    groups = np.array([r["family"] for r in rows])
    indices = np.arange(len(rows))
    folds = list(GroupKFold(4).split(indices, groups=groups))
    scores = {}
    best = None
    for kind in ("fixed", "groups", "tree", "extra", "boost"):
        # Fixed actions are individual solvers, chosen exclusively by validation.
        opts = list(range(6)) if kind == "fixed" else [0.0, 0.05, 0.15, 0.3, 0.6]
        valid = {opt: np.zeros(len(rows), bool) for opt in opts}
        for tr, va in folds:
            anchor = int(((t[tr] + fixed_clock[tr] <= LIMIT) & union[tr, None]).sum(axis=0).argmax())
            model = fit(kind, z[tr], t[tr], clock[tr], groups[tr], union[tr], anchor)
            frozen = model.scores(z[va])
            for v in opts:
                if kind == "fixed":
                    p = np.full(len(va), v)
                else:
                    s = frozen.copy()
                    s[:, anchor] += v + 1e-9
                    p = s.argmax(axis=1)
                c = fixed_clock if kind == "fixed" else clock
                valid[v][va] = union[va] & (t[va, p] + c[va, p] <= LIMIT)
        for v, ok in valid.items():
            per = [
                ok[groups == g].sum() / union[groups == g].sum()
                for g in np.unique(groups)
                if union[groups == g].any()
            ]
            quality = (int(ok.sum()), float(np.mean(per)))
            key = f"{kind}/{v:g}"
            scores[key] = dict(solved=quality[0], macro_coverage=quality[1])
            if best is None or quality > best[0]:
                best = (quality, kind, v, key)
    quality, kind, v, key = best
    anchor = (
        int(v) if kind == "fixed" else int(((t + fixed_clock <= LIMIT) & union[:, None]).sum(axis=0).argmax())
    )
    model = fit(kind, z, t, clock, groups, union, anchor)
    model.bias = 0.0 if kind == "fixed" else v
    joblib.dump(
        dict(
            source="algebra",
            solvers=LOCAL,
            normalized_solver_input=True,
            limit_s=LIMIT,
            algebra_rule=model,
            name=key,
        ),
        DIR / "model.joblib",
        compress=3,
    )
    put_json(
        DIR / "validation.json",
        dict(
            selected=key,
            development=len(rows),
            original_union=int(union.sum()),
            scores=scores,
            baseline_file_sha256=digest(PREVIOUS / "development_base_runs.csv.gz"),
        ),
    )
    tc, fc = overhead(held)
    with writer(
        DIR / "predictions.csv.gz",
        ["instance", "population", "index", "representation", "solver", "preparation_s", "inference_s"],
    ) as out:
        for i, r in enumerate(held):
            entry = zt[i : i + 1]
            start = perf_counter()
            j = model.anchor if model.kind == "fixed" else int(model.predict(entry)[0])
            dt = perf_counter() - start
            out.writerow(
                dict(
                    instance=r["instance"],
                    population=r["population"],
                    index=j,
                    solver=LOCAL[j % 3],
                    representation="base" if j < 3 else "eliminated",
                    preparation_s=(fc if kind == "fixed" else tc)[i, j],
                    inference_s=dt,
                )
            )
    files = (
        "PROTOCOL.md",
        "isolation.json",
        "development_features.csv.gz",
        "test_features.csv.gz",
        "development_eliminated_runs.csv.gz",
        "development_machines.json",
        "model.joblib",
        "validation.json",
        "predictions.csv.gz",
    )
    put_json(DIR / "freeze.json", {f: digest(DIR / f) for f in files})
    print(key, quality, len(held), flush=True)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    with threadpool_limits(1):
        train()
