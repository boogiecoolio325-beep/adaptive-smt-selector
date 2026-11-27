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
from .single_train import PROGRAM_FOLDS, isolated, matrix, observed, summarize_split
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
        np.array([origin(r["instance"]) for r in kept]),
        caps,
    )


def historical_times(rows, cache=None):
    keys = {r["instance"] for r in rows}
    if cache is not None:
        raw = archive(cache, keys)
        return np.array([observed(raw, r["instance"])[0] for r in rows])
    records = [
        r for fold in PROGRAM_FOLDS for r in read_table(DIR / fold / "reference.csv.gz") if r["instance"] in keys
    ]
    return align(rows, records)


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
    hist_t = historical_times(hist, cache)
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
    _, late, final = window_model.targets(local.t[long])
    wl = group_weights(local.groups[long])
    direct = window_model.head(kind, local.z[long], final, wl, anchor) if need_direct else None
    delayed = window_model.head(kind, local.z[long], late, wl, anchor) if need_late else None
    early = {}
    if early_needed:
        x = local.z[lrows]
        # Short runs only provide early targets. No imputed late outcome enters either long head.
        y = (local.t[lrows] <= 300.0).astype(float)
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
    return (data.t[rows] <= 300.0).astype(float)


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
            for bias in BIASES:
                m = full.copy()
                m[:, a] += bias + 1e-9
                pred = m.argmax(axis=1)
                ok = local.t[val][ids, pred] <= 1200.0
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


def prepare_training(profile, cache, extended):
    path = DIR / profile
    path.mkdir(parents=True, exist_ok=True)
    local, old, test = datasets(profile, cache)
    added = latency = None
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
    return local, old, test, added, latency, long, folds, fixed


def fit_selected(local, old, winner):
    kind, mode, aux, bias = winner
    if kind == "fixed":
        anchor = int((local.t[local.limits == 1200] <= 1200).sum(axis=0).argmax())
        return window_model.DeadlinePolicy(kind, anchor, mode, bias)
    anchor, early, late, direct = components(
        kind, local, old, np.arange(len(local)), np.arange(len(old)),
        need_direct=mode in ("direct", "combined"),
        need_late=mode in ("two_windows", "combined"),
        source_flags=(aux,),
        early_needed=mode != "direct",
    )
    return window_model.DeadlinePolicy(kind, anchor, mode, bias, early.get(aux), late, direct)


def train(profile, cache, workers):
    local, old, test, added, latency, long, folds, fixed = prepare_training(
        profile, cache, profile.startswith("incidence_")
    )
    scores = {("fixed", "direct", False, 0.0): fixed}
    with ThreadPoolExecutor(workers) as pool:
        for result in pool.map(lambda k: validate(k, local, old, folds), KINDS):
            scores.update(result)
    winner = max(scores, key=scores.get)
    rule = fit_selected(local, old, winner)
    kind, mode, aux, bias = winner
    name = f"{kind}/{mode}/historical{int(aux)}/bias{bias:g}"
    freeze_policy(
        profile, name, rule, winner, scores, ["method", "window", "use_archive", "anchor_bias"],
        local, test, added, latency, long, fixed,
    )
    print(profile, len(local), len(long), len(old), winner, scores[winner], flush=True)


def freeze_policy(profile, name, rule, winner, scores, columns, local, test, added, latency, long, fixed):
    from . import incidence

    path = DIR / profile
    extended = added is not None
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
            validation_instances=len(long),
            validation_union=int((local.t[long] <= 1200.0).any(axis=1).sum()),
            training_selected_fixed_covered=fixed,
            criterion="chosen solver belongs to the full-budget success set",
            columns=[*columns, "covered"],
            rows=[[*k, v] for k, v in scores.items()],
        ),
    )
    target_x = matrix(test)
    counts = checked_counts("later", test)
    with writer(path / "predictions.csv.gz", [*ID_FIELDS, "solver", "preparation_s", "inference_s"]) as out:
        for i, r in enumerate(test):
            start = perf_counter()
            if rule.kind == "fixed":
                j = rule.anchor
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


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, help="read the original CAV logs in place of the bundled reference rows")
    p.add_argument("--source", nargs="+", choices=PROFILES, default=list(PROFILES))
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    with threadpool_limits(1):
        for profile in args.source:
            train(profile, args.cache, args.workers)
