"""Train on 2025 development families and evaluate on new 2026 competition inputs."""

import argparse
import csv
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from .data import DATASET, DATASET_2026, LIMIT, SOLVERS, SOLVERS_2026, digest
from .experiment import (evaluate, load_data, save_csv, save_json, split, train_models,
                         tune)
from .features import FEATURES
from .learning import SEED, decision_rules
from .metrics import performance, replay


def novel_instances(previous, current):
    # Use all 2025 IDs, hashes, and features, including the 2025 held-out rows.
    # Exclusions use no solver outcomes from either year.
    new_id = ~np.isin(current.ids, previous.ids)
    new_hash = ~np.isin(current.hashes, previous.hashes)
    previous_vectors = {tuple(row) for row in previous.x}
    new_vector = np.array([tuple(row) not in previous_vectors for row in current.x])
    keep = new_id & new_hash & new_vector
    counts = dict(official=len(keep), repeat_path=int((~new_id).sum()),
                  repeat_formula_with_new_path=int((new_id & ~new_hash).sum()),
                  repeat_features_after_id_and_hash=int((new_id & new_hash & ~new_vector).sum()),
                  eligible=int(keep.sum()))
    return np.flatnonzero(keep), counts


def cohort_scores(development, train, current, test, model_name, result_dir):
    with (result_dir / "test_predictions.csv").open(newline="") as src:
        predictions = list(csv.DictReader(src))
    if [r["instance"] for r in predictions] != current.ids[test].tolist():
        raise ValueError("prediction IDs differ from evaluation cohort")
    choices = np.array([SOLVERS_2026.index(r["choice"]) for r in predictions])
    overhead = np.array([float(r["feature_s"]) + float(r["inference_s"]) for r in predictions])
    seen = np.isin(current.groups[test], development.groups[train])
    rows = []
    for label, mask in [("all_new", np.ones(len(test), dtype=bool)),
                        ("seen_top_family", seen), ("unseen_top_family", ~seen)]:
        idx = test[mask]
        if not len(idx):
            continue
        wall, ans = current.wall[idx], current.answered[idx]
        for i, solver in enumerate(SOLVERS_2026):
            rows.append(dict(cohort=label, policy=solver,
                             **performance(replay(wall, ans, np.full(len(idx), i)))))
        rows.append(dict(cohort=label, policy=model_name,
                         **performance(replay(wall, ans, choices[mask], overhead[mask]))))
    save_csv(result_dir / "cohorts.csv", rows)


def run(previous_path, current_path, model_path, result_dir):
    result_dir.mkdir(parents=True, exist_ok=True)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    previous = load_data(previous_path)
    train, held = split(previous)
    winner, configs, _, scores, _ = tune(previous, train, full_family_path=True)
    models = train_models(previous, train, configs)
    # Deployment uses the successor's official standalone Z3 configuration.
    joblib.dump(dict(format=1, solvers=SOLVERS_2026, limit_s=LIMIT, model=models[winner], probe=None),
                model_path, compress=3)
    if winner == "DecisionTree":
        save_json(model_path.with_suffix(".rules.json"), decision_rules(models[winner], SOLVERS_2026))
    save_csv(result_dir / "validation.csv", scores)
    protocol = dict(train_year=2025, test_year=2026, train_sha256=digest(previous_path),
                    model_sha256=digest(model_path), model=winner, configs=configs,
                    train_configs=SOLVERS, test_configs=SOLVERS_2026,
                    training_n=len(train), held_out_2025_n=len(held), seed=SEED,
                    features=len(FEATURES), limit_s=LIMIT,
                    training_families=sorted(set(previous.groups[train])),
                    held_out_families=sorted(set(previous.groups[held])))
    save_json(result_dir / "protocol.json", protocol)
    print(f"Frozen single-choice policy: {winner}", flush=True)

    current = load_data(current_path, SOLVERS_2026)
    test, counts = novel_instances(previous, current)
    save_json(result_dir / "cohort.json", dict(dataset_sha256=digest(current_path), **counts))
    summary = evaluate(current, train, test, configs, winner, models, None, result_dir,
                       training_data=previous, solvers=SOLVERS_2026)
    cohort_scores(previous, train, current, test, winner, result_dir)
    save_json(result_dir / "summary.json", summary)
    print(counts, summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-data", type=Path, default=DATASET)
    parser.add_argument("--test-data", type=Path, default=DATASET_2026)
    parser.add_argument("--model", type=Path, default=Path("artifacts/selector.joblib"))
    parser.add_argument("--out", type=Path, default=Path("results/external_2026"))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.train_data, args.test_data, args.model, args.out)
