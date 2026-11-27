"""Audit coverage against the solver union and the effect of training-set size."""

import csv
import json
from itertools import product
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from ..data import DATASET, DATASET_2026, LIMIT, SOLVERS, SOLVERS_2026
from ..experiment import load_data, save_json, split
from ..external import novel_instances
from ..learning import SEED, fit
from ..metrics import replay

RESULTS = Path("results")
EXTERNAL = RESULTS / "external_2026"


def predictions(data, indices, directory):
    with (directory / "test_predictions.csv").open(newline="") as src:
        rows = list(csv.DictReader(src))
    if [row["instance"] for row in rows] != data.ids[indices].tolist():
        raise ValueError("published prediction IDs differ from the test cohort")
    return rows


def audit(data, indices, rows, solvers):
    can = data.answered[indices] & (data.wall[indices] <= LIMIT)
    union = can.any(axis=1)
    direct = np.array([row["solved"] == "1" for row in rows])
    plan = np.array([row["plan_solved"] == "1" for row in rows])
    choices = np.array([solvers.index(row["choice"]) for row in rows])
    misses = union & ~direct
    if np.any((direct | plan) & ~union):
        raise ValueError("a published success is outside the union")
    fixed = int(can.sum(axis=0).argmax())
    gains = direct & ~can[:, fixed]
    losses = ~direct & can[:, fixed]
    discordant = int(gains.sum() + losses.sum())
    patterns = []
    for pattern in product((False, True), repeat=len(solvers)):
        match = (can == pattern).all(axis=1)
        patterns.append({
            "solvers": [s for s, present in zip(solvers, pattern) if present],
            "instances": int(match.sum()), "selector_solved": int((match & direct).sum()),
            "solvable_but_missed": int((match & misses).sum()),
            "plan_solved": int((match & plan).sum()),
        })
    family_rows = []
    for family in np.unique(data.groups[indices]):
        family_mask = data.groups[indices] == family
        family_rows.append(dict(family=family, instances=int(family_mask.sum()),
                                union=int((union & family_mask).sum()),
                                selector_solved=int((direct & family_mask).sum()),
                                gains=int((gains & family_mask).sum()), losses=int((losses & family_mask).sum())))
    return dict(instances=len(rows), fixed_solved=dict(zip(solvers, can.sum(axis=0).tolist())),
                union_solved=int(union.sum()), union_fastest_par2_s=float(data.cost[indices].min(axis=1).mean()),
                selector_solved=int(direct.sum()), plan_solved=int(plan.sum()), coverage_baseline=solvers[fixed],
                gains=int(gains.sum()), losses=int(losses.sum()),
                exact_mcnemar_p_under_instance_independence=binomtest(int(gains.sum()), discordant).pvalue if discordant else 1.0,
                missed_only_by_overhead=int((misses & can[np.arange(len(rows)), choices]).sum()),
                by_solver_set=patterns, by_family=family_rows)


def learning_curve(previous, train, current, test, rows):
    """Nested samples within each top-level family; preserve ordering for the full refit."""
    protocol = json.loads((EXTERNAL / "protocol.json").read_text())
    name = protocol["model"]
    config = protocol["configs"][name]
    groups = previous.groups[train]
    members = [train[groups == f] for f in np.unique(groups)]
    overhead = current.overhead[test] + np.array([float(row["inference_s"]) for row in rows])
    fractions = (0.10, 0.25, 0.50, 0.75, 1.0)
    records = {f: [] for f in fractions}
    for repetition in range(20):
        rng = np.random.default_rng(SEED + repetition)
        shuffled = [rng.permutation(group) for group in members]
        for fraction in fractions:
            if fraction == 1.0 and repetition > 0:
                continue
            sample = np.sort(np.concatenate([g[:max(1, round(fraction * len(g)))] for g in shuffled]))
            model = fit(name, previous.x[sample], previous.cost[sample], previous.groups[sample],
                        config["weight_power"], config["shrink"])
            choices = model.costs(current.x[test]).argmin(axis=1)
            if fraction == 1.0 and [SOLVERS_2026[j] for j in choices] != [r["choice"] for r in rows]:
                raise ValueError("the full refit differs from the frozen policy")
            out = replay(current.wall[test], current.answered[test], choices, overhead)
            records[fraction].append((len(sample), int(out.solved.sum()), float(out.par2.mean())))
    result = []
    for fraction, runs in records.items():
        sizes, solved, par2 = zip(*runs)
        result.append(dict(training_fraction=fraction, training_instances=sizes[0], repeats=len(runs),
                           mean_solved=float(np.mean(solved)), min_solved=min(solved), max_solved=max(solved),
                           mean_par2_s=float(np.mean(par2))))
    return result


def run():
    previous = load_data(DATASET)
    current = load_data(DATASET_2026, SOLVERS_2026)
    train, held = split(previous)
    test, _ = novel_instances(previous, current)
    rows = predictions(current, test, EXTERNAL)
    full_union = {str(year): dict(instances=len(d.ids), union_solved=int((d.cost <= LIMIT).any(axis=1).sum()))
                  for year, d in [(2025, previous), (2026, current)]}
    summary = dict(full_competition=full_union,
                   family_holdout_2025=audit(previous, held, predictions(previous, held, RESULTS), SOLVERS),
                   external_2026=audit(current, test, rows, SOLVERS_2026),
                   training_size_diagnostic=learning_curve(previous, train, current, test, rows))
    save_json(RESULTS / "solver_union.json", summary)


if __name__ == "__main__":
    run()
