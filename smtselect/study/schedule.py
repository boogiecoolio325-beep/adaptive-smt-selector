"""Learn a time allocation and a terminal solver together using only development replays."""
from dataclasses import dataclass
from itertools import product
from time import perf_counter

import numpy as np

from .models import design, family_weights
from .policy_tree import RegretTree
from .replay import criterion, prefix_grid, replay, summary


def actions(limit):
    return [(main, prefix) for prefix in prefix_grid(limit) for main in range(3)
            if all(s != main for s, _ in prefix)]


def replay_actions(wall, ans, selected, overhead, limit, plans):
    selected = np.asarray(selected)
    if np.any(selected < 0) or np.any(selected >= len(plans)):
        raise ValueError("invalid schedule action")
    solved, elapsed, cost = np.zeros(len(wall), bool), np.empty(len(wall)), np.empty(len(wall))
    for i in np.unique(selected):
        mask = selected == i
        main, prefix = plans[i]
        solved[mask], elapsed[mask], cost[mask] = replay(wall[mask], ans[mask], main, overhead[mask], limit, prefix)
    return solved, elapsed, cost


@dataclass
class ScheduleModel:
    tree: RegretTree
    plans: list

    def choose(self, x):
        return self.tree.predict(design(x)).argmin(axis=1)


def learn(x, wall, ans, groups, folds, overhead, inference, limit):
    plans = actions(limit)
    z = design(x)
    costs = np.column_stack([replay(wall, ans, main, overhead, limit, prefix)[2] for main, prefix in plans])
    target = (costs - costs.min(axis=1, keepdims=True)) / (2 * limit)
    weights = family_weights(groups, .5)
    trials = {}
    winner = None
    for depth, leaf, power in product((1, 3), (8, 24), (0., .5)):
        name = f"policy{depth}-schedule-leaf{leaf}-weight{power:g}"
        chosen = np.zeros(len(x), int)
        latency = np.zeros(len(x))
        for f in sorted(set(folds)):
            val = folds == f
            keep = ~val
            tree = RegretTree(depth, leaf).fit(z[keep], target[keep], family_weights(groups[keep], power))
            policy = ScheduleModel(tree, plans)
            xv = x[val]
            chosen[val] = policy.choose(xv)
            times = []
            for i in np.linspace(0, len(xv) - 1, min(12, len(xv)), dtype=int):
                start = perf_counter()
                policy.choose(xv[i:i+1])
                times.append(perf_counter() - start)
            latency[val] = np.median(times)
        result = replay_actions(wall, ans, chosen, overhead + inference + latency, limit, plans)
        score = trials[name] = summary(result, weights)
        if winner is None or criterion(score) < winner[0]:
            winner = criterion(score), name, depth, leaf, power
    _, name, depth, leaf, power = winner
    model = ScheduleModel(RegretTree(depth, leaf).fit(z, target, family_weights(groups, power)), plans)
    return model, name, trials
