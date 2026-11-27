"""Measure the contribution of input features in union hits for the frozen CAV model families."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from smtselect.features import FEATURES
from smtselect.study.data import put_json, read_table
from .motifs import WIDTH
from .official_model import transform
from .single_features import DIR, checked_counts
from .single_model import design, fit
from .single_score import align
from .single_train import groups, matrix
from .standalone import SOLVERS

GROUPS = ("raw_dag", "algebra", "neighborhoods")


def mask(z, blocks, keep):
    if set(keep) == set(GROUPS):
        return z
    out = z.copy()
    for name, column in blocks.items():
        if name not in keep:
            out[:, column] = 0.0
    return out


def evaluate(profile, workers):
    path = DIR / profile
    data = read_table(DIR / "cav.csv.gz")
    hist = checked_counts("cav", data)
    idx = {r["instance"]: i for i, r in enumerate(data)}
    train = read_table(path / "training.csv.gz")
    test = read_table(path / "predictions.csv.gz")
    tr = np.array([idx[r["instance"]] for r in train])
    va = np.array([idx[r["instance"]] for r in test])
    x = design(matrix(data), hist)
    numeric = transform(np.zeros((1, len(FEATURES)))).shape[1]
    blocks = {
        "raw_dag": slice(0, numeric),
        "algebra": slice(numeric, x.shape[1] - 2 * WIDTH),
        "neighborhoods": slice(x.shape[1] - 2 * WIDTH, None),
    }
    z, zt = x[tr], x[va]
    train_cost = np.array([float(data[i]["feature_s"]) for i in tr])
    elapsed = np.array([float(r["preparation_s"]) + float(r["inference_s"]) for r in test])
    t = np.array([[float(r[s]) for s in SOLVERS] for r in train])
    val = align(test, read_table(path / "reference.csv.gz"))
    union = (val <= 300.0).any(axis=1)
    row = np.arange(len(va))
    group = np.array([groups(r["instance"], profile) for r in train])
    winner = json.loads((path / "validation.json").read_text())["winner"]
    kind, aux, bias, _ = winner
    all_actions = np.array([SOLVERS.index(r["solver"]) for r in test])
    matched = val[row, all_actions] + elapsed <= 300.0
    correct_full = val[row, all_actions] <= 300.0
    cases = [
        GROUPS,
        ("raw_dag",),
        ("raw_dag", "algebra"),
        ("raw_dag", "neighborhoods"),
        ("algebra", "neighborhoods"),
    ]

    def ablate(keep):
        model = fit(kind, aux, mask(z, blocks, keep), t, train_cost, group)
        model.bias = bias
        pred = model.choose(mask(zt, blocks, keep))
        if keep == GROUPS and not np.array_equal(pred, all_actions):
            raise ValueError("full reproduction changed the frozen solver choices")
        correct = val[row, pred] <= 300.0
        ok = val[row, pred] + elapsed <= 300.0
        return {
            "kept": keep,
            "correct_choice": int(correct.sum()),
            "prediction_coverage": float(correct.sum() / union.sum()),
            "solved": int(ok.sum()),
            "coverage": float(ok.sum() / union.sum()),
            "gain_against_full": int((ok & ~matched).sum()),
            "loss_against_full": int((matched & ~ok).sum()),
        }

    with ThreadPoolExecutor(workers) as ex:
        results = list(ex.map(ablate, cases))
    model = joblib.load(path / "model.joblib")["single"]
    families = np.array([r["instance"].split("/")[0] for r in test])
    permutation = {}
    for name, column in blocks.items():
        scores = []
        membership_scores = []
        for repeat in range(5):
            rng = np.random.default_rng(2025 + repeat)
            altered = zt.copy()
            for family in np.unique(families):
                same = np.flatnonzero(families == family)
                altered[same, column] = zt[rng.permutation(same), column]
            pred = model.choose(altered)
            scores.append(int((val[row, pred] + elapsed <= 300.0).sum()))
            membership_scores.append(int((val[row, pred] <= 300.0).sum()))
        permutation[name] = {
            "correct_choice": membership_scores,
            "average_extra_prediction_misses": float(correct_full.sum() - np.mean(membership_scores)),
            "solved": scores,
            "average_extra_misses": float(matched.sum() - np.mean(scores)),
        }
    put_json(
        path / "coverage_ablation.json",
        dict(
            total=len(test),
            union=int(union.sum()),
            full_correct_choice=int(correct_full.sum()),
            matched_full=int(matched.sum()),
            retrained=results,
            within_test_family_permutation=permutation,
        ),
    )
    print(profile, [(r["kept"], r["solved"]) for r in results], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--source",
        choices=("single_program", "single_family"),
        nargs="+",
        default=("single_program", "single_family"),
    )
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    with threadpool_limits(1):
        for profile in args.source:
            evaluate(profile, args.workers)
