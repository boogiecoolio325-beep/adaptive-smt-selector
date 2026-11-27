"""Select both input representation and one binary offline; verify the resulting single call."""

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
from .rewrite_data import DIR, COLUMNS, check_lock
from .rewrite_model import Samples, Rule, Action, settings
from .score import outcome


def features(side):
    rows = read_table(DIR / f"{side}_features.csv.gz")
    x = np.array([[float(r[k]) for k in COLUMNS] for r in rows])
    return rows, x


def measured(path, rows):
    outcomes = collapse_local(path)
    if set(outcomes) != {r["instance"] for r in rows}:
        raise ValueError("trials do not cover every input")
    return np.array(
        [
            [
                t if status in ("sat", "unsat") else np.inf
                for status, t in (outcomes[r["instance"]][s] for s in LOCAL)
            ]
            for r in rows
        ]
    )


def costs(rows):
    reduced = np.array([float(r["feature_s"]) + float(r["stage_s"]) for r in rows])
    base = np.array([float(r["base_preparation_s"]) for r in rows])
    return base, reduced


def reference(side, rows):
    base, reduced = costs(rows)
    old = measured(DIR / f"{side}_base_runs.csv.gz", rows)
    new = measured(DIR / f"{side}_reduced_runs.csv.gz", rows)
    both = np.column_stack((old, new))
    overhead = np.column_stack([reduced + base] * 3 + [reduced] * 3)
    return both, overhead


def quality(ok, oracle, groups):
    per = [
        ok[groups == g].sum() / oracle[groups == g].sum()
        for g in np.unique(groups)
        if oracle[groups == g].any()
    ]
    return int(ok.sum()), float(np.mean(per))


def fit():
    rows, x = features("development")
    held, xt = features("test")
    actual, overhead = reference("development", rows)
    base, reduced = costs(rows)
    groups = np.array([r["family"] for r in rows])
    augrows, za = features("augmented")
    aux_ids = {r["reduced_sha256"] for r in augrows}
    if aux_ids & {r["reduced_sha256"] for r in [*rows, *held]} or {r["family"] for r in augrows} & set(
        groups
    ):
        raise ValueError("augmentation and real populations overlap")
    ta = measured(DIR / "augmented_runs.csv.gz", augrows)
    aug = Samples(
        za, ta, np.array([[float(r["feature_s"])] for r in augrows]), np.array([r["family"] for r in augrows])
    )
    folds = list(GroupKFold(4).split(x, groups=groups))
    oracle = np.isfinite(actual).any(axis=1)
    best = None
    scores = {}

    def take(name, rank, record):
        nonlocal best
        scores[name] = dict(solved=rank[0], family_coverage=rank[1])
        if best is None or rank > best[0]:
            best = rank, name, record

    for solver in range(3):
        take(
            "canonical_fixed/" + LOCAL[solver],
            quality(actual[:, solver] + base <= LIMIT, oracle, groups),
            ("canonical_fixed", solver, None, 0.0, None),
        )
    for mode in ("reduced", "joint"):
        only = mode == "reduced"
        time = actual[:, 3:] if only else actual
        price = overhead[:, 3:] if only else overhead
        data = Samples(x, time, price, groups)
        for conf in settings():
            if not only and (conf.augmentation or conf.method.startswith("fixed")):
                continue
            pure = conf.method.startswith("fixed") or conf.method == "arithmetic"
            opts = (
                [("anchor", 0.0)]
                if pure
                else [(f, b) for f in ("anchor", "arithmetic") for b in (0.0, 0.2, 0.5)]
            )
            ok = {o: np.zeros(len(x), bool) for o in opts}
            for train, val in folds:
                model = Rule.fit(conf, data.subset(train), aug)
                p = model.values(x[val])
                model.predict(x[val[:1]])
                t = perf_counter()
                model.predict(x[val[1:2]])
                infer = perf_counter() - t
                for fb, b in opts:
                    j = model.default(x[val], fb)
                    vote = p.copy()
                    vote[np.arange(len(val)), j] += b + 1e-10
                    c = vote.argmax(axis=1)
                    ok[fb, b][val] = time[val, c] + price[val, c] + infer <= LIMIT
            for fb, b in opts:
                name = f"{mode}/{conf.key}/{fb}{b:g}"
                take(name, quality(ok[fb, b], oracle, groups), (mode, -1, conf, b, fb))
    _, name, (mode, const, conf, b, fb) = best
    if mode == "canonical_fixed":
        action = Action(mode, None, const)
    else:
        chosen = Samples(
            x,
            actual[:, 3:] if mode == "reduced" else actual,
            overhead[:, 3:] if mode == "reduced" else overhead,
            groups,
        )
        rule = Rule.fit(conf, chosen, aug)
        rule.bias = b
        rule.fallback = fb
        action = Action(mode, rule)
    put_json(
        DIR / "validation.json",
        dict(
            selected=name,
            scores=scores,
            development=len(rows),
            union=int(oracle.sum()),
            folds={g: i for i, (_, va) in enumerate(folds) for g in np.unique(groups[va])},
        ),
    )
    joblib.dump(
        dict(
            source="rewrite",
            solvers=LOCAL,
            limit_s=LIMIT,
            normalized_solver_input=True,
            action=action,
            name=name,
        ),
        DIR / "model.joblib",
        compress=3,
    )
    base, reduced = costs(held)
    with writer(
        DIR / "predictions.csv.gz",
        ["instance", "solver", "index", "representation", "preparation_s", "inference_s"],
    ) as out:
        for i, row in enumerate(held):
            t = perf_counter()
            j = int(action.predict(xt[i : i + 1])[0])
            elapsed = perf_counter() - t
            prep = base[i] if mode == "canonical_fixed" else reduced[i] + (base[i] if j < 3 else 0.0)
            out.writerow(
                dict(
                    instance=row["instance"],
                    solver=LOCAL[j % 3],
                    index=j,
                    representation="base" if j < 3 else "reduced",
                    preparation_s=prep,
                    inference_s=elapsed,
                )
            )
    locked = (
        "PROTOCOL.md",
        "AUGMENTATION.md",
        "REPRESENTATION.md",
        "isolation.json",
        "development_features.csv.gz",
        "test_features.csv.gz",
        "development_base_runs.csv.gz",
        "development_reduced_runs.csv.gz",
        "development_machines.json",
        "augmented_features.csv.gz",
        "augmented_runs.csv.gz",
        "model.joblib",
        "predictions.csv.gz",
        "validation.json",
    )
    put_json(DIR / "freeze.json", {n: digest(DIR / n) for n in locked})
    print(name, best[0], int(oracle.sum()), flush=True)


def score():
    check_lock()
    rows, x = features("test")
    p = read_table(DIR / "predictions.csv.gz")
    if [r["instance"] for r in rows] != [r["instance"] for r in p]:
        raise ValueError("predictions/outcomes order mismatch")
    t, _ = reference("test", rows)
    base, reduced = costs(rows)
    index = np.array([int(r["index"]) for r in p])
    n = len(rows)
    idx = np.arange(n)
    cost = np.array([float(r["preparation_s"]) + float(r["inference_s"]) for r in p])
    ok = t[idx, index] + cost <= LIMIT
    us = np.isfinite(t)
    original = us[:, :3].any(axis=1)
    rewritten = us[:, 3:].any(axis=1)
    joint = original | rewritten
    family = np.array([r["family"] for r in rows])
    fs = np.column_stack([base] * 3 + [reduced] * 3)
    available = t + fs <= LIMIT
    names = [f"{rep}/{s}" for rep in ("base", "reduced") for s in LOCAL]
    best = int(available.sum(axis=0).argmax())
    resp = dict(
        total=n,
        primary=outcome(ok, joint),
        original_union=outcome(ok & original, original),
        rewritten_union=outcome(ok & rewritten, rewritten),
        intersection_of_reference_sets=int((original & rewritten).sum()),
        outside_original=int((ok & ~original).sum()),
        lost_to_preparation=int((us[idx, index] & ~ok).sum()),
        choice_counts={name: int((index == i).sum()) for i, name in enumerate(names)},
        fixed={name: outcome(available[:, i], joint) for i, name in enumerate(names)},
        fixed_solver_only={name: outcome(us[:, i], joint) for i, name in enumerate(names)},
        best_fixed=names[best],
        gained_over_best_fixed=int((ok & ~available[:, best]).sum()),
        lost_to_best_fixed=int((~ok & available[:, best]).sum()),
        family={g: outcome(ok[family == g], joint[family == g]) for g in np.unique(family)},
    )
    put_json(DIR / "results.json", resp)
    with writer(
        DIR / "outcomes.csv.gz",
        ["instance", "choice", "solved", "base_union", "reduced_union", "joint_union", "solving_actions"],
    ) as out:
        for i, r in enumerate(rows):
            out.writerow(
                dict(
                    instance=r["instance"],
                    choice=names[index[i]],
                    solved=int(ok[i]),
                    base_union=int(original[i]),
                    reduced_union=int(rewritten[i]),
                    joint_union=int(joint[i]),
                    solving_actions="|".join(name for j, name in enumerate(names) if us[i, j]),
                )
            )
    print(resp, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("fit", "score"))
    with threadpool_limits(limits=1):
        (fit if p.parse_args().stage == "fit" else score)()
