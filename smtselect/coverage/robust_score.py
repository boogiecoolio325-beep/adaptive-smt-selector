"""Grade a locked family-robust policy on its reference table or independent live trials."""

import argparse
import numpy as np
from smtselect.fastest.local import LOCAL
from smtselect.study.data import read_table, put_json
from .algebra_data import DIR as ALG
from .algebra_score import grade
from .algebra_train import source
from .motif_data import evaluation
from .robust_data import DIR, check
from .robust_train import PROFILES
from .score import outcome


def replay(rows, w, a, names, limit, fixed_cost):
    choices = np.array([names.index(r["solver"]) for r in rows])
    idx = np.arange(len(rows))
    time = np.array([float(r["preparation_s"]) + float(r["inference_s"]) for r in rows])
    union = (a & (w <= limit)).any(axis=1)
    fixed = a & (w + fixed_cost <= limit)
    ok = a[idx, choices] & (w[idx, choices] + time <= limit)
    best = int(fixed.sum(axis=0).argmax())
    return dict(
        total=len(rows),
        selector=outcome(ok, union),
        best_fixed=names[best],
        fixed={s: outcome(fixed[:, j], union) for j, s in enumerate(names)},
        gained_over_best_fixed=int((ok & ~fixed[:, best]).sum()),
        lost_to_best_fixed=int((~ok & fixed[:, best]).sum()),
    )


def score(profile):
    d = DIR / profile
    check(d)
    if profile == "robust_local":
        previous = read_table(d / "previous_predictions.csv.gz")
        features = read_table(ALG / "test_features.csv.gz")
        if [r["instance"] for r in previous] != [r["instance"] for r in features]:
            raise ValueError("historical reference order differs")
        w = source(ALG / "test_base_runs.csv.gz", features)
        cost = np.array([float(r["base_preparation_s"]) for r in features])[:, None]
        put_json(d / "previous_results.json", replay(previous, w, np.isfinite(w), LOCAL, 5.0, cost))
        grade(d, [dict(r, population="prospective") for r in read_table(DIR / "new_features.csv.gz")])
    else:
        rows = read_table(d / "predictions.csv.gz")
        w, a, names = evaluation(
            "graph25" if profile == "robust25" else "graph26", [r["instance"] for r in rows]
        )
        doc = replay(rows, w, a, names, 1200.0, 0.0)
        put_json(d / "results.json", doc)
        print(profile, doc["selector"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", choices=PROFILES, required=True)
    score(p.parse_args().source)
