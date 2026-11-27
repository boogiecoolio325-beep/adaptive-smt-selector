"""Score frozen test predictions once, using archived runs from the matching source."""
import argparse
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np

from smtselect.data import digest
from .data import ROOT, SOURCES, label_fields, labels, put_json, read_table, records, writer
from .replay import replay
from .schedule import actions, replay_actions
from .train import LOCKED_FILES, runtimes


def performance(outcome, families):
    solved, elapsed, par = outcome
    groups = np.unique(families)
    return dict(solved=int(solved.sum()), solved_pct=100 * float(solved.mean()),
                mean_elapsed_s=float(elapsed.mean()), mean_par2_s=float(par.mean()),
                macro_solved_pct=100 * float(np.mean([solved[families == f].mean() for f in groups])),
                macro_par2_s=float(np.mean([par[families == f].mean() for f in groups])))


def compare(outcomes, solvers, names, groups):
    stats = {n: performance(o, groups) for n, o in outcomes.items()}
    # Each yardstick uses its own strongest fixed solver, selected in hindsight on the test set.
    most = min(solvers, key=lambda s: (-stats[s]["solved"], stats[s]["mean_par2_s"]))
    fastest = min(solvers, key=lambda s: stats[s]["mean_par2_s"])
    oracle = outcomes["oracle"][0]
    available = int(oracle.sum())
    count_room = available - stats[most]["solved"]
    par_room = stats[fastest]["mean_par2_s"] - stats["oracle"]["mean_par2_s"]
    headroom = {}
    for n in names:
        mask, base = outcomes[n][0], outcomes[most][0]
        if (mask & ~oracle).any():
            raise ValueError(f"solved outside the recorded union: {n}")
        count_gain = int(mask.sum() - base.sum())
        par_gain = stats[fastest]["mean_par2_s"] - stats[n]["mean_par2_s"]
        headroom[n] = dict(gained=int((mask & ~base).sum()), lost=int((base & ~mask).sum()),
                           net=count_gain, missed_union=int((oracle & ~mask).sum()),
                           union_coverage_pct=100 * int(mask.sum()) / available if available else None,
                           solved_headroom_recovered_pct=100 * count_gain / count_room if count_room else None,
                           par2_reduction_pct=100 * par_gain / stats[fastest]["mean_par2_s"],
                           par2_headroom_recovered_pct=100 * par_gain / par_room if par_room > 0 else None)
    return dict(instances=len(groups), best_fixed_count=most, best_fixed_par2=fastest, metrics=stats,
                union=available, headroom_count=count_room, headroom_par2_s=par_room, comparison=headroom)


def score(source, directory, cache):
    dest = directory / source
    frozen = json.loads((dest / "freeze.json").read_text())
    if set(frozen) != set(LOCKED_FILES) or any(digest(dest / n) != v for n, v in frozen.items()):
        raise ValueError(f"frozen input mismatch: {source}")
    limit, solvers = SOURCES[source]
    test = read_table(dest / "test_features.csv.gz")
    preds = read_table(dest / "test_predictions.csv.gz")
    plan = json.loads((dest / "validation.json").read_text())
    ids = [r["instance"] for r in test]
    if len(set(ids)) != len(ids) or ids != [r["instance"] for r in preds]:
        raise ValueError("predictions do not exactly match the test manifest")
    path = dest / "test_labels.csv.gz"
    if cache:
        runs = records(source, cache, set(ids))
        with writer(path, ["instance", *label_fields(solvers)]) as w:
            w.writerows(dict(instance=k, **labels(k, runs)) for k in ids)
    observations = read_table(path)
    if ids != [r["instance"] for r in observations]:
        raise ValueError("labels do not exactly match the test manifest")
    for row in observations:
        if {row[f"{s}_result"] for s in solvers} >= {"sat", "unsat"}:
            raise ValueError(f"contradictory answers: {row['instance']}")
    wall, ans = runtimes(observations, solvers)
    families = np.array([r["family"] for r in test])
    features = np.array([float(r["feature_s"]) for r in test])
    main = np.array([solvers.index(p["choice"]) for p in preds])
    old = np.array([solvers.index(p["legacy_choice"]) for p in preds])
    infer = np.array([float(p["inference_s"]) for p in preds])
    legacy_infer = np.array([float(p["legacy_inference_s"]) for p in preds])
    action_id = np.array([int(p["joint_action"]) for p in preds])
    joint_infer = np.array([float(p["joint_inference_s"]) for p in preds])
    best = np.where(ans & (wall <= limit), wall, 2 * limit).argmin(axis=1)
    outcomes = {s: replay(wall, ans, i, 0., limit) for i, s in enumerate(solvers)}
    outcomes.update(legacy_tree=replay(wall, ans, old, features + legacy_infer, limit),
                    single=replay(wall, ans, main, features + infer, limit),
                    single_with_probes=replay(wall, ans, main, features + infer, limit, plan["adaptive_prefix"]),
                    joint=replay_actions(wall, ans, action_id, features + infer + joint_infer, limit, actions(limit)),
                    static_schedule=replay(wall, ans, plan["static_main"], 0., limit, plan["static_prefix"]),
                    oracle=replay(wall, ans, best, 0., limit))
    outcomes["adaptive_schedule"] = outcomes[plan["schedule_method"]]
    names = ["legacy_tree", "single", "single_with_probes", "joint", "adaptive_schedule", "static_schedule"]
    def section(mask):
        return compare({n: tuple(a[mask] for a in o) for n, o in outcomes.items()}, solvers, names, families[mask])
    result = section(np.ones(len(ids), bool))
    result.update(source=source, limit_s=limit, model=plan["chosen"], selected_solver=Counter(p["choice"] for p in preds),
                  overhead_s={"mean_feature": float(features.mean()), "mean_inference": float(infer.mean()),
                              "mean_joint_inference_additional": float(joint_infer.mean())},
                  schedule_method=plan["schedule_method"], joint_action_counts=Counter(map(int, action_id)),
                  by_family={g: section(families == g) for g in np.unique(families)},
                  labels_sha256=digest(path))
    with writer(dest / "outcomes.csv.gz", ["instance", *[f"{n}_{s}" for n, s in
                itertools.product(outcomes, ("solved", "elapsed_s", "par2_s"))]]) as dst:
        for i, key in enumerate(ids):
            row = dict(instance=key)
            for n, (success, elapsed, par) in outcomes.items():
                row.update({f"{n}_solved":int(success[i]), f"{n}_elapsed_s":elapsed[i], f"{n}_par2_s":par[i]})
            dst.writerow(row)
    put_json(dest / "results.json", result)
    print(source, json.dumps({n: (v["solved"], round(v["mean_par2_s"], 2)) for n, v in result["metrics"].items()}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT)
    p.add_argument("--cache", type=Path, help="extract test labels from the pinned sources; otherwise use shipped labels")
    args = p.parse_args()
    for src in SOURCES:
        score(src, args.output, args.cache)
