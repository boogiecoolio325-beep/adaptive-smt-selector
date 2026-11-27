"""Choose a routing policy using developmental solver answers only, then freeze its actions."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from smtselect.data import digest
from smtselect.study.data import TEST_FAMILIES, read_table, writer, put_json
from . import single_model
from .matched import ordered_key
from .single_features import DIR, ID_FIELDS, NAMES, archive, checked_counts
from .standalone import SOLVERS
from .temporal import origin

PROFILES = ("single_family", "single_program", "single_temporal", "single_cold")
PROGRAM_FOLDS = tuple(f"cav_fold{i}" for i in range(4))
HISTORICAL_TESTS = (*PROFILES[:2], *PROGRAM_FOLDS)
KINDS = ("fixed", "cluster24", "cluster64", "tree", "extra", "forest", "boost", "mlp", "neighbors")
BIASES = (0.0, 0.1, 0.3)


def groups(key, profile):
    return key.split("/")[0] if profile == "single_family" else origin(key)


def program_fold(key):
    hashed = ordered_key(origin(key), "cav-strict/v1")
    return int.from_bytes(hashed[:8], "big") % 4


def isolated(training, test, group_profile):
    blocked = [set(r[c] for r in test) for c in ID_FIELDS]
    held_groups = {groups(r["instance"], group_profile) for r in test} if group_profile else set()
    out = []
    for row in training:
        if group_profile and groups(row["instance"], group_profile) in held_groups:
            continue
        if any(row[c] in ids for c, ids in zip(ID_FIELDS, blocked)):
            continue
        out.append(row)
        for c, ids in zip(ID_FIELDS, blocked):
            ids.add(row[c])
    return out


def partition(profile, historical, later):
    if profile == "single_family":
        test = [r for r in historical if groups(r["instance"], profile) in TEST_FAMILIES]
    elif profile == "single_program" or profile in PROGRAM_FOLDS:
        fold = 0 if profile == "single_program" else PROGRAM_FOLDS.index(profile)
        test = [r for r in historical if program_fold(r["instance"]) == fold]
    else:
        test = later
    blocked_profile = None if profile == "single_temporal" else profile
    train = isolated(historical, test, blocked_profile)
    for col in ID_FIELDS:
        if {r[col] for r in train} & {r[col] for r in test}:
            raise ValueError("overlapping training and test " + col)
    return train, test


def observed(archive_rows, key):
    times, answers = [], []
    for column in archive_rows:
        value = column[key]
        status = value["sat_result"] if value["status"] else value["result"]
        if status in ("sat", "unsat") and not 0 <= value["rtime"]:
            raise ValueError("invalid solved wall time")
        answers.append(status)
        times.append(float(value["rtime"]) if value["status"] and status in ("sat", "unsat") else np.inf)
    if {"sat", "unsat"}.issubset(answers):
        raise ValueError("contradictory reference answers: " + key)
    return times, answers


def matrix(rows):
    return np.array([[float(r[c]) for c in NAMES] for r in rows], np.float32)


def summarize_split(dev, test, profile):
    def sets(records):
        names = [r["instance"] for r in records]
        return {
            "samples": len(records),
            "families": len({k.split("/")[0] for k in names}),
            "programs": len({origin(k) for k in names}),
        }

    return {
        "development": sets(dev),
        "test": sets(test),
        "shared_identifiers": {c: len({r[c] for r in dev} & {r[c] for r in test}) for c in ID_FIELDS},
        "shared_programs": len({origin(r["instance"]) for r in dev} & {origin(r["instance"]) for r in test}),
        "grouping": "family" if profile == "single_family" else "program",
    }


def validation(option, z, t, prep, group, splits, caps=None, membership=False):
    kind, aux = option
    n = len(t)
    learned = kind != "fixed"
    biases = BIASES if learned else (0.0,)
    actual = {b: np.zeros(n, bool) for b in biases}
    for fi, (tr, va) in enumerate(splits):
        if caps is None:
            train_t = t[tr]
            train_prep = prep[tr]
            cutoff = np.full(len(va), 300.0)
        else:
            train_t = t[tr] * (300.0 / caps[tr, None])
            train_prep = prep[tr] * (300.0 / caps[tr])
            cutoff = caps[va]
        if membership:
            train_prep = np.zeros(len(tr))
        policy = single_model.fit(kind, aux, z[tr], train_t, train_prep, group[tr])
        values = policy.scores(z[va])
        infer = 0.0
        if policy.kind != "fixed" and not membership:
            start = perf_counter()
            policy.choose(z[va[:1]])
            infer = perf_counter() - start
        for b in biases:
            biased = values.copy()
            biased[:, policy.anchor] += b + 1e-9
            pred = biased.argmax(axis=1)
            elapsed = t[va, pred] + (prep[va] + infer if policy.kind != "fixed" and not membership else 0.0)
            actual[b][va] = elapsed <= cutoff
    return [(kind, aux, b, int(v.sum())) for b, v in actual.items()]


def save_policy(
    profile, dev, test, hists, test_hists, times, workers, cap=300.0, variable_caps=None, membership=False
):
    path = DIR / profile
    path.mkdir(parents=True, exist_ok=True)
    x = matrix(dev)
    costs = np.array([float(r["feature_s"]) for r in dev])
    group = np.array([groups(r["instance"], profile) for r in dev])
    splits = list(GroupKFold(n_splits=min(4, len(set(group)))).split(x, groups=group))
    folded = np.zeros(len(x), int)
    for f, (_, v) in enumerate(splits):
        folded[v] = f
    with writer(path / "training.csv.gz", [*ID_FIELDS, "fold", "budget_s", *SOLVERS]) as out:
        for i, (r, w) in enumerate(zip(dev, times)):
            out.writerow(
                {
                    **{c: r[c] for c in ID_FIELDS},
                    "fold": folded[i],
                    "budget_s": variable_caps[i] if variable_caps is not None else 300.0,
                    **dict(zip(SOLVERS, w)),
                }
            )
    put_json(path / "isolation.json", summarize_split(dev, test, profile))
    z = single_model.design(x, hists)
    options = [
        (k, a)
        for k in KINDS
        for a in ((False,) if k == "fixed" or profile in PROGRAM_FOLDS else (False, True))
    ]

    def evaluate(option):
        return validation(option, z, times, costs, group, splits, variable_caps, membership)

    with ThreadPoolExecutor(workers) as pool:
        scores = [r for rows in pool.map(evaluate, options) for r in rows]
    winner = max(scores, key=lambda r: r[-1])
    kind, aux, bias, _ = winner
    train_times = times if variable_caps is None else times * (300.0 / variable_caps[:, None])
    train_prep = costs if variable_caps is None else costs * (300.0 / variable_caps)
    if membership:
        train_prep = np.zeros(len(times))
    rule = single_model.fit(kind, aux, z, train_times, train_prep, group)
    rule.bias = bias
    desc = f"{kind}/aux{int(aux)}/bias{bias:g}"
    bundle = dict(
        single=rule, source=profile, solvers=SOLVERS, limit_s=cap, normalized_solver_input=False, name=desc
    )
    joblib.dump(bundle, path / "model.joblib", compress=3)
    put_json(
        path / "validation.json",
        {"winner": winner, "columns": ["estimator", "auxiliary", "anchor_bias", "covered"], "scores": scores},
    )
    # The cluster audit is independent of the winning policy and never chooses an alternative action.
    audit = single_model.fit("cluster24", False, z, train_times, train_prep, group)
    tx = matrix(test)
    tz = single_model.design(tx, test_hists)
    if audit.kind == "fixed":
        train_clusters = np.zeros(len(dev), int)
        test_clusters = np.zeros(len(test), int)
    else:
        train_clusters = audit.head.predict(audit.embedding(z))
        test_clusters = audit.head.predict(audit.embedding(tz))
    buckets = {}
    tt = times <= (300.0 if variable_caps is None else variable_caps[:, None])
    for c in np.unique(train_clusters):
        m = train_clusters == c
        buckets[str(c)] = {"count": int(m.sum()), "successes": tt[m].sum(axis=0).tolist()}
    put_json(path / "cluster_training.json", buckets)
    with writer(
        path / "predictions.csv.gz", [*ID_FIELDS, "solver", "preparation_s", "inference_s", "cluster"]
    ) as out:
        for i, r in enumerate(test):
            start = perf_counter()
            if rule.kind == "fixed":
                j = rule.anchor
                prep = 0.0
            else:
                j = int(rule.choose(single_model.design(tx[i : i + 1], test_hists[i : i + 1]))[0])
                prep = float(r["feature_s"])
            out.writerow(
                {
                    **{c: r[c] for c in ID_FIELDS},
                    "solver": SOLVERS[j],
                    "preparation_s": prep,
                    "inference_s": perf_counter() - start,
                    "cluster": int(test_clusters[i]),
                }
            )
    immutable = (
        "training.csv.gz",
        "isolation.json",
        "validation.json",
        "cluster_training.json",
        "model.joblib",
        "predictions.csv.gz",
    )
    put_json(path / "freeze.json", {f: digest(path / f) for f in immutable})
    print(profile, len(dev), len(test), winner, flush=True)


def train(profile, cache, workers):
    historical = read_table(DIR / "cav.csv.gz")
    later = read_table(DIR / "later.csv.gz")
    dev, test = partition(profile, historical, later)
    keys = {r["instance"] for r in dev}
    raw = archive(cache, keys)
    times = np.array([observed(raw, r["instance"])[0] for r in dev])
    index = {r["instance"]: i for i, r in enumerate(historical)}
    hist = checked_counts("cav", historical)
    h = hist[[index[r["instance"]] for r in dev]]
    if profile in HISTORICAL_TESTS:
        htest = hist[[index[r["instance"]] for r in test]]
        cap = 300.0
    else:
        htest = checked_counts("later", later)
        cap = 1200.0
    save_policy(profile, dev, test, h, htest, times, workers, cap, membership=profile in PROGRAM_FOLDS)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", choices=(*PROFILES, *PROGRAM_FOLDS), nargs="+", default=list(PROFILES))
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    with threadpool_limits(1):
        for profile in a.source:
            train(profile, a.cache, a.workers)
