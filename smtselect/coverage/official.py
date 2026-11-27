"""Re-score the original fixed, disjoint public cohorts using solved union as the training objective."""

import argparse
from itertools import product
from time import perf_counter

import joblib
import numpy as np
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from smtselect.data import DATASET, DATASET_2026, SOLVERS, SOLVERS_2026, digest
from smtselect.experiment import load_data, split
from smtselect.external import novel_instances
from smtselect.study.data import put_json, writer
from .features import ROOT
from .official_model import fit, transform
from .score import outcome


def prepare():
    old = load_data(DATASET)
    new = load_data(DATASET_2026, SOLVERS_2026)
    tr, held = split(old)
    ext, _ = novel_instances(old, new)
    columns = np.arange(old.x.shape[1]) != 0
    # The first column is formula_bytes. Match the previous global structural fingerprint.
    blocked = {tuple(v) for d, ids in [(old, held), (new, ext)] for v in d.x[ids][:, columns]}
    hashes = set(old.hashes[held]) | set(new.hashes[ext])
    paths = set(old.ids[held]) | set(new.ids[ext])
    tr = np.array(
        [
            i
            for i in tr
            if old.ids[i] not in paths
            and old.hashes[i] not in hashes
            and tuple(old.x[i, columns]) not in blocked
        ]
    )
    return old, new, tr, held, ext


def train(source):
    old, new, tr, held, ext = prepare()
    enriched = source in ("temporal26", "program26")
    cross = source != "family25"
    groups = np.array([s.rsplit("/", 1)[0] for s in old.ids[tr]]) if cross else old.groups[tr]
    if enriched:
        from .temporal import cohort, origin
        from .rewrite_data import COLUMNS
        from .rewrite_model import encode

        tr, signatures = cohort(old, new, ext, source == "program26")
        groups = np.array([origin(k) for k in old.ids[tr]])
    d, test, names = (new, ext, SOLVERS_2026) if cross else (old, held, SOLVERS)
    dest = ROOT / "official" / source
    dest.mkdir(parents=True, exist_ok=True)
    z = transform(old.x[tr])
    xt = transform(d.x[test])
    w = old.wall[tr]
    a = old.answered[tr]
    time = old.overhead[tr].copy()
    held_time = d.overhead[test].copy()
    if enriched:

        def add_structure(vectors, ids, times):
            rows = [signatures[k] for k in ids]
            extra = encode(np.array([[float(r[c]) for c in COLUMNS] for r in rows]))
            times += np.array([float(r["feature_s"]) for r in rows])
            return np.column_stack((vectors, extra))

        z = add_structure(z, old.ids[tr], time)
        xt = add_structure(xt, d.ids[test], held_time)
    idx = np.arange(len(tr))
    best = None
    scores = {}
    oracle = (a & (w <= 1200.0)).any(axis=1)
    options = [
        ("fixed", "absolute", False),
        *product(("tree", "forest", "extra", "boost", "mlp"), ("absolute", "contrast"), (False, True)),
    ]
    for kind, target, aug in options:
        ok = {b: np.zeros(len(tr), bool) for b in ((0.0,) if kind == "fixed" else (0.0, 0.1, 0.3, 0.6))}
        for train, val in GroupKFold(4).split(idx, groups=groups):
            rule = fit(kind, target, aug, z[train], w[train], a[train], time[train], groups[train])
            if rule.model is None:
                pred = rule.predict(z[val])
                ok[0.0][val] = a[val, pred] & (w[val, pred] <= 1200.0)
                continue
            values = rule.model.predict(z[val])
            rule.predict(z[val[:1]])
            t = perf_counter()
            rule.predict(z[val[1:2]])
            lat = perf_counter() - t
            for b, out in ok.items():
                adjusted = values.copy()
                adjusted[:, rule.anchor] += b + 1e-10
                p = adjusted.argmax(axis=1)
                out[val] = a[val, p] & (w[val, p] + time[val] + lat <= 1200.0)
        for b, out in ok.items():
            rate = float(
                np.mean(
                    [
                        out[groups == g].sum() / oracle[groups == g].sum()
                        for g in np.unique(groups)
                        if oracle[groups == g].any()
                    ]
                )
            )
            value = (int(out.sum()), rate)
            key = f"{kind}/{target}/augment{int(aug)}/bias{b:g}"
            scores[key] = dict(solved=value[0], family_coverage=rate)
            if best is None or value > best[0]:
                best = value, key, (kind, target, aug, b)
    value, key, (kind, target, aug, b) = best
    fitted = fit(kind, target, aug, z, w, a, time, groups)
    fitted.bias = b
    put_json(
        dest / "validation.json",
        dict(selected=key, training=len(tr), training_union=int(oracle.sum()), scores=scores),
    )
    joblib.dump(
        dict(
            source=source,
            solvers=names,
            limit_s=1200.0,
            normalized_solver_input=False,
            official=fitted,
            enriched=enriched,
        ),
        dest / "model.joblib",
        compress=3,
    )
    choices = []
    overhead = []
    for i in range(len(test)):
        t = perf_counter()
        p = int(fitted.predict(xt[i : i + 1])[0])
        elapsed = perf_counter() - t
        choices.append(p)
        overhead.append(elapsed + (float(held_time[i]) if fitted.model is not None else 0.0))
    selected = np.array(choices)
    w = d.wall[test]
    a = d.answered[test]
    idx = np.arange(len(test))
    valid = a & (w <= 1200.0)
    union = valid.any(axis=1)
    ok = a[idx, selected] & (w[idx, selected] + overhead <= 1200.0)
    with writer(
        dest / "predictions.csv.gz", ["instance", "solver", "overhead_s", "solved", "in_union"]
    ) as out:
        for i, v in enumerate(test):
            out.writerow(
                dict(
                    instance=d.ids[v],
                    solver=names[selected[i]],
                    overhead_s=overhead[i],
                    solved=int(ok[i]),
                    in_union=int(union[i]),
                )
            )
    with writer(dest / "development_ids.csv.gz", ["instance", "group"]) as out:
        for i, g in zip(tr, groups):
            out.writerow(dict(instance=old.ids[i], group=g))
    seen = np.isin(d.groups[test], np.unique(old.groups[tr]))
    strongest = int(valid.sum(axis=0).argmax())
    result = dict(
        total=len(test),
        selector=outcome(ok, union),
        fixed={n: outcome(valid[:, j], union) for j, n in enumerate(names)},
        best_fixed=names[strongest],
        gained_over_best_fixed=int((ok & ~valid[:, strongest]).sum()),
        lost_to_best_fixed=int((~ok & valid[:, strongest]).sum()),
        seen_family=outcome(ok[seen], union[seen]),
        unseen_family=outcome(ok[~seen], union[~seen]),
        family={
            g: outcome(ok[d.groups[test] == g], union[d.groups[test] == g]) for g in np.unique(d.groups[test])
        },
        model_sha256=digest(dest / "model.joblib"),
    )
    put_json(dest / "results.json", result)
    print(source, key, result, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", choices=("family25", "cross26", "temporal26", "program26"), required=True)
    with threadpool_limits(limits=1):
        train(p.parse_args().source)
