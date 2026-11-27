"""Compare model families under the same multi-label success criterion in all four outer folds."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from threadpoolctl import threadpool_limits

from smtselect.data import digest
from smtselect.study.data import put_json, read_table, writer
from .score import outcome
from .single_features import DIR, checked_counts
from .single_model import design, fit
from .single_score import align
from .single_train import PROGRAM_FOLDS, matrix
from .standalone import SOLVERS
from .temporal import origin

DEST = DIR / "comparison"
METHODS = ("cluster24", "tree", "forest", "extra", "boost", "mlp")


def freeze(workers):
    data = read_table(DIR / "cav.csv.gz")
    index = {r["instance"]: i for i, r in enumerate(data)}
    z = design(matrix(data), checked_counts("cav", data))
    details = {}
    with writer(DEST / "predictions.csv.gz", ["instance", "formula_sha256", "fold", "selector", *METHODS]) as out:
        for name in PROGRAM_FOLDS:
            path = DIR / name
            dev = read_table(path / "training.csv.gz")
            test = read_table(path / "predictions.csv.gz")
            validation = json.loads((path / "validation.json").read_text())
            tr = np.array([index[r["instance"]] for r in dev])
            va = np.array([index[r["instance"]] for r in test])
            x, xt = z[tr], z[va]
            times = np.array([[float(r[s]) for s in SOLVERS] for r in dev])
            groups = np.array([origin(r["instance"]) for r in dev])
            expected = [r["solver"] for r in test]

            def estimate(kind):
                option = max((r for r in validation["scores"] if r[0] == kind), key=lambda r: r[-1])
                _, early_target, bias, _ = option
                if early_target:
                    raise ValueError("expected only full-budget membership labels")
                model = fit(kind, False, x, times, np.zeros(len(tr)), groups)
                model.bias = bias
                chosen = [SOLVERS[i] for i in model.choose(xt)]
                if kind == validation["winner"][0] and chosen != expected:
                    raise ValueError("refit changed the published winning method")
                return kind, option, chosen

            with ThreadPoolExecutor(workers) as pool:
                fits = list(pool.map(estimate, METHODS))
            details[name] = {kind: option for kind, option, _ in fits}
            for i, row in enumerate(test):
                out.writerow(
                    dict(instance=row["instance"], formula_sha256=row["formula_sha256"], fold=name,
                         selector=expected[i], **{kind: chosen[i] for kind, _, chosen in fits})
                )
            print(name, len(test), flush=True)
    put_json(DEST / "validation_choices.json", details)
    put_json(DEST / "freeze.json", {f: digest(DEST / f) for f in ("predictions.csv.gz", "validation_choices.json")})


def score():
    for f, h in json.loads((DEST / "freeze.json").read_text()).items():
        if digest(DEST / f) != h:
            raise ValueError("changed model comparison predictions")
    rows = read_table(DEST / "predictions.csv.gz")
    runs = [r for fold in PROGRAM_FOLDS for r in read_table(DIR / fold / "reference.csv.gz")]
    fixed = align(rows, runs) <= 300.0
    union = fixed.any(axis=1)
    count = fixed.sum(axis=1)
    groups = np.array([r["fold"] for r in rows])
    report = {}
    for name in (*METHODS, "selector"):
        chosen = np.array([SOLVERS.index(r[name]) for r in rows])
        correct = fixed[np.arange(len(rows)), chosen]
        report[name] = {
            "prediction": outcome(correct, union),
            "only_one_hit": int((correct & (count == 1)).sum()),
            "one_or_two_hit": int((correct & (count < 3)).sum()),
            "by_fold": {f: int(correct[groups == f].sum()) for f in PROGRAM_FOLDS},
        }
    put_json(DEST / "results.json", dict(instances=len(rows), union=int(union.sum()), models=report))
    print({k: v["prediction"]["solved"] for k, v in report.items()}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("freeze", "score"))
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    with threadpool_limits(1):
        if a.stage == "freeze":
            freeze(a.workers)
        else:
            score()
