"""Fit short and late completion probabilities using only eligible historical measurements."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from smtselect.data import digest
from smtselect.study.data import read_table, writer, put_json
from . import matched, window_model
from .single_features import DIR, ID_FIELDS, archive, checked_counts
from .single_model import design
from .single_score import align
from .single_train import isolated, matrix, observed, summarize_split
from .standalone import SOLVERS
from .temporal import origin

PROFILES = ("window_temporal", "window_cold", "incidence_temporal", "incidence_cold")
KINDS = ("cluster24", "tree", "extra", "forest", "boost", "mlp", "cluster_forest", "pairwise")
MODES = ("early", "two_windows", "combined")
BIASES = (0.0, 0.04, 0.1)


@dataclass
class Sample:
    rows: list
    z: np.ndarray
    t: np.ndarray
    cost: np.ndarray
    groups: np.ndarray
    limits: np.ndarray

    def __len__(self):
        return len(self.rows)


def sample(source, all_rows, kept, times, caps):
    idx = {r["instance"]: i for i, r in enumerate(all_rows)}
    hist = checked_counts(source, all_rows)[[idx[r["instance"]] for r in kept]]
    return Sample(
        kept,
        design(matrix(kept), hist),
        times,
        np.array([float(r["feature_s"]) for r in kept]),
        np.array([origin(r["instance"]) for r in kept]),
        caps,
    )


def datasets(profile, cache):
    target = read_table(DIR / "later.csv.gz")
    cold = "single_cold" if profile.endswith("_cold") else None
    matching = read_table(DIR / "matched.csv.gz")
    historical = read_table(DIR / "cav.csv.gz")
    dev = isolated(matching, target, cold)
    ids = {r["instance"] for r in dev}
    manifest = {r["instance"]: r for r in read_table(matched.DIR / "training_inputs.csv.gz")}
    records = []
    for node in ("node4", "node5"):
        for r in read_table(matched.DIR / node / "reference.csv.gz"):
            if manifest[r["instance"]]["node"] != node:
                raise ValueError("historical run assigned to wrong node")
            if r["instance"] in ids:
                records.append(r)
    dev_t = align(dev, records)
    caps = np.array([float(manifest[r["instance"]]["budget_s"]) for r in dev])
    hist = isolated(historical, target, cold)
    hist = isolated(hist, dev, None)
    runs = archive(cache, {r["instance"] for r in hist})
    hist_t = np.array([observed(runs, r["instance"])[0] for r in hist])
    loc = sample("matched", matching, dev, dev_t, caps)
    old = sample("cav", historical, hist, hist_t, np.full(len(hist), 300.0))
    return loc, old, target


def group_weights(names):
    _, idx, count = np.unique(names, return_inverse=True, return_counts=True)
    w = count[idx].astype(float) ** -0.15
    return w / w.mean()


def components(
    kind,
    local,
    old,
    lrows,
    orows,
    need_direct=True,
    need_late=True,
    source_flags=(False, True),
    early_needed=True,
):
    long = lrows[local.limits[lrows] == 1200]
    if not len(long):
        raise ValueError("at least one full-budget historical example is required")
    anchor = int((local.t[long] <= 1200).sum(axis=0).argmax())
    _, late, final = window_model.targets(local.t[long], local.cost[long])
    wl = group_weights(local.groups[long])
    direct = window_model.head(kind, local.z[long], final, wl, anchor) if need_direct else None
    delayed = window_model.head(kind, local.z[long], late, wl, anchor) if need_late else None
    early = {}
    if early_needed:
        x = local.z[lrows]
        # Short runs only provide early targets. No imputed late outcome enters either long head.
        y = (local.t[lrows] + local.cost[lrows, None] <= 300.0).astype(float)
        w = group_weights(local.groups[lrows])
        for use_archive in source_flags:
            if use_archive and len(orows):
                aux = t_early(old, orows)
                wo = group_weights(old.groups[orows]) * (0.5 * len(w) / len(orows))
                xx, yy, ww = np.vstack((x, old.z[orows])), np.vstack((y, aux)), np.r_[w, wo]
            else:
                xx, yy, ww = x, y, w
            early[use_archive] = window_model.head(kind, xx, yy, ww, anchor)
    return anchor, early, delayed, direct


def t_early(data, rows):
    return (data.t[rows] + data.cost[rows, None] <= 300.0).astype(float)


def options(kind):
    yield (kind, "direct", False)
    for use_archive in (False, True):
        for mode in MODES:
            yield (kind, mode, use_archive)


def validate(kind, local, old, folds):
    scores = {(*c, b): 0 for c in options(kind) for b in BIASES}
    for tr, extra, val in folds:
        a, e, l, d = components(kind, local, old, tr, extra)
        late = np.clip(l.scores(local.z[val]), 0, 1)
        direct = np.clip(d.scores(local.z[val]), 0, 1)
        early = {flag: np.clip(model.scores(local.z[val]), 0, 1) for flag, model in e.items()}
        ids = np.arange(len(val))
        for key in options(kind):
            _, mode, use_old = key
            full = window_model.probabilities(early[use_old], late, direct, mode)
            rule = window_model.DeadlinePolicy(
                kind,
                a,
                mode,
                0.0,
                e[use_old] if mode != "direct" else None,
                l if mode in ("combined", "two_windows") else None,
                d if mode in ("combined", "direct") else None,
            )
            start = perf_counter()
            rule.choose(local.z[val[:1]])
            inference = perf_counter() - start
            for bias in BIASES:
                m = full.copy()
                m[:, a] += bias + 1e-9
                pred = m.argmax(axis=1)
                ok = local.t[val][ids, pred] + local.cost[val] + inference <= 1200.0
                scores[(*key, bias)] += int(ok.sum())
    return scores


def training_manifest(path, local, old, folds):
    with writer(
        path / "training.csv.gz", [*ID_FIELDS, "source", "budget_s", "validation_fold", *SOLVERS]
    ) as out:
        for source, data in (("matched", local), ("cav", old)):
            fold = np.where(data.limits == 1200, -1, -2)
            if source == "matched":
                for i, (_, _, val) in enumerate(folds):
                    fold[val] = i
            for i, r in enumerate(data.rows):
                out.writerow(
                    {
                        **{c: r[c] for c in ID_FIELDS},
                        "source": source,
                        "budget_s": int(data.limits[i]),
                        "validation_fold": int(fold[i]),
                        **dict(zip(SOLVERS, data.t[i])),
                    }
                )


def train(profile, cache, workers):
    path = DIR / profile
    path.mkdir(parents=True, exist_ok=True)
    local, old, test = datasets(profile, cache)
    extended = profile.startswith("incidence_")
    if extended:
        from . import incidence

        lookup = {(r["instance"], r["formula_sha256"]): r for r in read_table(DIR / "incidence.csv.gz")}
        incidence.add_sample(local, lookup)
        incidence.add_sample(old, lookup)
        testcase = [lookup[r["instance"], r["formula_sha256"]] for r in test]
        added = np.array([[float(r[n]) for n in incidence.NAMES] for r in testcase])
        latency = np.array([float(r["feature_s"]) for r in testcase])
    long = np.flatnonzero(local.limits == 1200.0)
    folds = []
    fixed = 0
    for _, vi in GroupKFold(4).split(long, groups=local.groups[long]):
        val = long[vi]
        avoid = list(set(local.groups[val]))
        tr = np.flatnonzero(~np.isin(local.groups, avoid))
        aux = np.flatnonzero(~np.isin(old.groups, avoid))
        if set(local.groups[val]) & (set(local.groups[tr]) | set(old.groups[aux])):
            raise ValueError("a validation source entered the training fold")
        long_tr = tr[local.limits[tr] == 1200.0]
        best = int((local.t[long_tr] <= 1200.0).sum(axis=0).argmax())
        fixed += int((local.t[val, best] <= 1200.0).sum())
        folds.append((tr, aux, val))
    training_manifest(path, local, old, folds)
    put_json(
        path / "isolation.json",
        dict(
            matched=summarize_split(local.rows, test, profile),
            auxiliary=summarize_split(old.rows, test, profile),
            long_rows=len(long),
            short_rows=len(local) - len(long),
            between_sources={
                c: len({r[c] for r in local.rows} & {r[c] for r in old.rows}) for c in ID_FIELDS
            },
        ),
    )
    scores = {("fixed", "direct", False, 0.0): fixed}
    with ThreadPoolExecutor(workers) as pool:
        for result in pool.map(lambda k: validate(k, local, old, folds), KINDS):
            scores.update(result)
    winner = max(scores, key=scores.get)
    kind, mode, aux, bias = winner
    anchor = int((local.t[long] <= 1200).sum(axis=0).argmax())
    if kind == "fixed":
        rule = window_model.DeadlinePolicy(kind, anchor, mode, bias)
    else:
        ar, e, l, d = components(
            kind,
            local,
            old,
            np.arange(len(local)),
            np.arange(len(old)),
            need_direct=mode in ("direct", "combined"),
            need_late=mode in ("two_windows", "combined"),
            source_flags=(aux,),
            early_needed=mode != "direct",
        )
        rule = window_model.DeadlinePolicy(kind, ar, mode, bias, e.get(aux), l, d)
    name = f"{kind}/{mode}/historical{int(aux)}/bias{bias:g}"
    bundle = dict(
        single=rule,
        source=profile,
        solvers=SOLVERS,
        limit_s=1200.0,
        normalized_solver_input=False,
        name=name,
        incidence=extended,
    )
    joblib.dump(bundle, path / "model.joblib", compress=3)
    put_json(
        path / "validation.json",
        dict(
            winner=list(winner),
            covered=scores[winner],
            columns=["method", "window", "use_archive", "anchor_bias", "covered"],
            rows=[[*k, v] for k, v in scores.items()],
        ),
    )
    target_x = matrix(test)
    counts = checked_counts("later", test)
    with writer(path / "predictions.csv.gz", [*ID_FIELDS, "solver", "preparation_s", "inference_s"]) as out:
        for i, r in enumerate(test):
            start = perf_counter()
            if kind == "fixed":
                j = anchor
                prep = 0.0
            else:
                vector = design(target_x[i : i + 1], counts[i : i + 1])
                if extended:
                    vector = incidence.augment(vector, added[i : i + 1])
                j = int(rule.choose(vector)[0])
                prep = float(r["feature_s"]) + (float(latency[i]) if extended else 0.0)
            out.writerow(
                {
                    **{c: r[c] for c in ID_FIELDS},
                    "solver": SOLVERS[j],
                    "preparation_s": prep,
                    "inference_s": perf_counter() - start,
                }
            )
    files = ("model.joblib", "validation.json", "training.csv.gz", "isolation.json", "predictions.csv.gz")
    put_json(path / "freeze.json", {f: digest(path / f) for f in files})
    print(profile, len(local), len(long), len(old), winner, scores[winner], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--source", nargs="+", choices=PROFILES, default=list(PROFILES))
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    with threadpool_limits(1):
        for profile in args.source:
            train(profile, args.cache, args.workers)
