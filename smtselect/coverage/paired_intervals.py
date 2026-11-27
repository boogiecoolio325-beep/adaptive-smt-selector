"""Resample source programs to quantify paired differences in successful-set coverage."""

from collections import defaultdict
from itertools import chain

import numpy as np

from smtselect.study.data import put_json, read_table
from .deployment import deployed_profile
from .single_features import DIR
from .single_train import PROGRAM_FOLDS
from .standalone import SOLVERS
from .temporal import origin


def coverage_stats(totals):
    eligible, selected = totals[:, 0], totals[:, 1]
    fixed = totals[:, 2:]
    gains = selected[:, None] - fixed
    measures = np.column_stack((selected, gains.min(axis=1), gains))
    return 100 * measures / eligible[:, None]


def summarize(profiles, seconds, repetitions=10000, seed=2026):
    groups = defaultdict(lambda: np.zeros(2 + len(SOLVERS), dtype=np.int64))
    seen = set()
    tables = (read_table(DIR / p / "outcomes.csv.gz") for p in profiles)
    for row in chain.from_iterable(tables):
        if int(row["budget_s"]) != seconds:
            continue
        key = row["instance"]
        if key in seen:
            raise ValueError(f"repeated test formula {key}")
        seen.add(key)
        members = set(filter(None, row["successful_candidates"].split("|")))
        hit = row["solver"] in members
        if hit != bool(int(row["correct_choice"])) or bool(members) != bool(int(row["in_union"])):
            raise ValueError(f"inconsistent successful set for {key}")
        groups[origin(key)] += [bool(members), hit, *(s in members for s in SOLVERS)]
    counts = np.stack([groups[k] for k in sorted(groups)])
    point = coverage_stats(counts.sum(axis=0, keepdims=True))[0]
    rng = np.random.default_rng(seed)
    values = []
    for start in range(0, repetitions, 128):
        n = min(128, repetitions - start)
        samples = rng.integers(len(counts), size=(n, len(counts)))
        totals = counts[samples].sum(axis=1)
        values.extend(coverage_stats(totals[totals[:, 0] > 0]))
    bounds = np.quantile(values, [0.025, 0.975], axis=0)
    names = ["coverage_pct", "advantage_over_best_fixed_pp", *(f"advantage_over_{s}_pp" for s in SOLVERS)]
    estimates = {
        name: dict(observed=value, lower=lo, upper=hi)
        for name, value, (lo, hi) in zip(names, point, bounds.T)
    }
    return dict(
        instances=len(seen), source_programs=len(groups), repetitions=repetitions,
        repetitions_with_solvable_inputs=len(values), seed=seed, estimates=estimates,
    )


if __name__ == "__main__":
    reports = {role: summarize([deployed_profile(role)], 1200) for role in ("primary", "unseen_program")}
    reports["cav_source_folds"] = summarize(PROGRAM_FOLDS, 300)
    put_json(DIR / "paired_intervals.json", reports)
