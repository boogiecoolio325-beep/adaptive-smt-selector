"""Score frozen top-1 choices against the archived or independently measured run records."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import adjusted_mutual_info_score

from smtselect.data import digest
from smtselect.study.data import (
    ROOT as PREVIOUS,
    SOURCES as HIST,
    label_fields,
    put_json,
    read_table,
    writer,
)
from smtselect.study.replay import replay
from smtselect.study.train import runtimes
from .local import ROOT
from .models import winners
from .profiles import PROFILES, collapse_local, competition, encode
from .train import ROLES, TIMED, classification, feature_index


def check_lock():
    frozen = json.loads((ROOT / "freeze.json").read_text())
    for f, sha in frozen.items():
        if digest(ROOT / f) != sha:
            raise ValueError(f"frozen input mismatch: {f}")


def base_accuracy(y, p, groups, major):
    stats = classification(y, p, groups)
    keep = y >= 0
    if not keep.any():
        return stats
    correct = p[keep] == y[keep]
    base = major[keep] == y[keep]

    def freq(z):
        return np.bincount(z, minlength=3) / len(z)

    shuffled = float(freq(y[keep]) @ freq(p[keep]))
    within = 0.0
    for g in np.unique(groups[keep]):
        sub = keep & (groups == g)
        within += sub.sum() * float(freq(y[sub]) @ freq(p[sub]))
    stats.update(
        gained_over_majority=int((correct & ~base).sum()),
        lost_to_majority=int((~correct & base).sum()),
        shuffled_accuracy=shuffled,
        within_family_shuffled_accuracy=within / int(keep.sum()),
    )
    return stats


def case_metrics(wall, ans, choices, overhead, limit):
    ok, elapsed, par = replay(wall, ans, choices, overhead, limit)
    return dict(solved=int(ok.sum()), mean_elapsed_s=float(elapsed.mean()), mean_par2_s=float(par.mean()))


def cluster_evidence(cl, y, p, names, training):
    out = []
    for desc in training:
        k = desc["cluster"]
        mask = cl == k
        valid = mask & (y >= 0)
        hist = np.bincount(y[valid], minlength=3)
        out.append(
            dict(
                **desc,
                test_instances=int(mask.sum()),
                test_winner_counts=hist.tolist(),
                test_predicted_counts=np.bincount(p[valid], minlength=3).tolist(),
                test_winner=names[hist.argmax()] if hist.sum() else None,
                heldout_accuracy=float((y[valid] == p[valid]).mean()) if valid.any() else None,
            )
        )
    good = y >= 0
    return dict(
        clusters=out,
        adjusted_mutual_information=float(adjusted_mutual_info_score(y[good], cl[good]))
        if good.any()
        else None,
    )


def score(source, cache=None):
    dest = ROOT / source
    limit, names = PROFILES[source]
    preds = read_table(dest / "test_predictions.csv.gz")
    ids = [r["instance"] for r in preds]
    if ids != [r["instance"] for r in read_table(dest / "test_ids.csv.gz")]:
        raise ValueError("prediction manifest mismatch")
    path = dest / "test_labels.csv.gz"
    if source in HIST:
        original = {r["instance"]: r for r in read_table(PREVIOUS / source / "test_labels.csv.gz")}
        rows = [original[k] for k in ids]
    elif source == "local":
        result = collapse_local(dest / "test_runs.csv.gz")
        if set(result) != set(ids):
            raise ValueError("incomplete fresh experiment")
        rows = [encode(k, result[k], names) for k in ids]
    elif cache:
        result = competition(source, cache, set(ids))
        rows = [encode(k, result[k], names) for k in ids]
    else:
        rows = read_table(path)
    if [r["instance"] for r in rows] != ids:
        raise ValueError("test labels do not match frozen IDs")
    if source not in HIST and (source == "local" or cache):
        with writer(path, ["instance", *label_fields(names)]) as w:
            w.writerows(rows)
    features = feature_index((dest if source == "local" else ROOT) / "test_features.csv.gz")
    overhead = np.array([float(features[k]["feature_s"]) for k in ids])
    groups = np.array([k.split("/")[0] for k in ids])
    wall, ans = runtimes(rows, names)
    y, times = winners(wall, ans, limit)
    choices = {role: np.array([int(r[role]) for r in preds]) for role in (*ROLES, "old_cost")}
    paired = read_table(dest / "ablation_predictions.csv.gz")
    if ids != [r["instance"] for r in paired]:
        raise ValueError("ablation IDs differ from the test manifest")
    for role in ("without_normalization", "without_cluster"):
        choices[role] = np.array([int(r[role]) for r in paired])
    majority = choices["majority"]
    scores = {role: base_accuracy(y, selected, groups, majority) for role, selected in choices.items()}
    families = {
        g: {
            r: classification(y[groups == g], p[groups == g], groups[groups == g]) for r, p in choices.items()
        }
        for g in np.unique(groups)
    }
    costs = {}
    staging = np.zeros(len(ids))
    fixed_preparation = np.zeros(len(ids))
    if source == "local":
        common = feature_index(dest / "normalization.csv.gz")
        staging = np.array([float(common[k]["stage_s"]) for k in ids])
        fixed_preparation = staging + np.array([float(common[k]["normalization_s"]) for k in ids])
    for role in TIMED:
        latency = np.array([float(r[role + "_inference_s"]) for r in preds])
        costs[role] = case_metrics(wall, ans, choices[role], overhead + staging + latency, limit)
        costs[role]["mean_inference_s"] = float(latency.mean())
    for i, n in enumerate(names):
        costs[n] = case_metrics(wall, ans, i, fixed_preparation, limit)
    solver_only = {role: case_metrics(wall, ans, selected, 0, limit) for role, selected in choices.items()}
    solver_only.update({name: case_metrics(wall, ans, i, 0, limit) for i, name in enumerate(names)})
    good = y >= 0
    counts = np.bincount(y[good], minlength=3)
    cluster_desc = json.loads((dest / "clusters.json").read_text())
    evidence = {}
    for role, training in cluster_desc.items():
        cl = np.array([int(r[role + "_cluster"]) for r in preds])
        evidence[role] = cluster_evidence(cl, y, choices[role], names, training)
    ordered = np.sort(times, axis=1)
    multiple = good & np.isfinite(ordered[:, 1])
    narrow = multiple & (ordered[:, 1] <= 1.10 * ordered[:, 0])
    margins = {
        "only_one_solved": good & ~multiple,
        "runner_up_within_10_percent": narrow,
        "runner_up_more_than_10_percent_slower": multiple & ~narrow,
    }
    oracle_solved = np.isfinite(ordered[:, 0])
    stats = dict(
        source=source,
        limit_s=limit,
        solvers=names,
        total=len(y),
        eligible=int(good.sum()),
        all_failed=int(np.isinf(times).all(axis=1).sum()),
        valid_ties=int(((~good) & np.isfinite(times).any(axis=1)).sum()),
        winner_counts=counts.tolist(),
        development_majority=names[majority[0]],
        uniform_random_accuracy=1 / 3,
        test_best_constant_accuracy=float(counts.max() / counts.sum()) if counts.sum() else None,
        scores=scores,
        all_case_performance=costs,
        solver_only_performance=solver_only,
        oracle=dict(
            solved=int(oracle_solved.sum()),
            mean_par2_s=float(np.where(oracle_solved, ordered[:, 0], 2 * limit).mean()),
        ),
        by_winning_margin={
            label: {
                role: classification(y[mask], choices[role][mask], groups[mask])
                for role in ("cluster", "majority")
            }
            for label, mask in margins.items()
        },
        mean_preprocessing_s=float(overhead.mean()),
        mean_fixed_preparation_s=float(fixed_preparation.mean()),
        family_results=families,
        cluster_evidence=evidence,
    )
    if source == "local":
        raw = read_table(dest / "test_runs.csv.gz")
        decisions = []
        for repeat in range(3):
            trial_rows = {k: {} for k in ids}
            for r in raw:
                if int(r["repeat"]) == repeat:
                    trial_rows[r["instance"]][r["solver"]] = r["result"], float(r["seconds"])
            trial = [encode(k, trial_rows[k], names) for k in ids]
            decisions.append(winners(*runtimes(trial, names), limit)[0])
        stable = good & np.all(np.stack(decisions) == y, axis=0)
        stats["same_winner_in_all_three_repeats"] = int(stable.sum())
        stats["stable_winner_scores"] = {
            role: classification(y[stable], choices[role][stable], groups[stable])
            for role in ("cluster", "majority", "old_cost")
        }
        stats["scored_on_canonical_solver_input"] = True
    put_json(dest / "results.json", stats)
    print(source, stats["eligible"], {r: round(s["accuracy"] or 0, 4) for r, s in scores.items()}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", nargs="+", choices=PROFILES, default=list(PROFILES))
    p.add_argument("--archives", type=Path)
    a = p.parse_args()
    check_lock()
    for src in a.source:
        score(src, a.archives)
