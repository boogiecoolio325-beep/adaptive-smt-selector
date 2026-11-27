"""Replay archived first-answer times under a shared budget."""
from itertools import permutations, product

import numpy as np


def replay(wall, accepted, main, overhead, limit, prefix=()):
    main = np.broadcast_to(np.asarray(main, int), len(wall))
    elapsed = np.broadcast_to(np.asarray(overhead, float), len(wall)).copy().clip(0, limit)
    solved = np.zeros(len(wall), bool)
    idx = np.arange(len(wall))
    for solver, cap in prefix:
        active = ~solved & (main != solver) & (elapsed < limit)
        available = np.minimum(cap, limit - elapsed)
        solved |= active & accepted[:, solver] & (wall[:, solver] <= available)
        elapsed += np.where(active, np.minimum(available, wall[:, solver]), 0.)
    available = np.maximum(0., limit - elapsed)
    active = ~solved & (available > 0)
    solved |= active & accepted[idx, main] & (wall[idx, main] <= available)
    elapsed += np.where(active, np.minimum(available, wall[idx, main]), 0.)
    return solved, elapsed, np.where(solved, elapsed, 2 * limit)


def prefix_grid(limit):
    yield ()
    for count in (1, 2):
        for order in permutations(range(3), count):
            for caps in product((.0025, .01, .04, .12), repeat=count):
                yield tuple((s, p * limit) for s, p in zip(order, caps))


def summary(outcome, weights):
    solved, elapsed, par = outcome
    return dict(weighted_par2=float(np.average(par, weights=weights)), mean_par2=float(par.mean()),
                solved=int(solved.sum()), mean_elapsed_s=float(elapsed.mean()))


def criterion(score):
    return score["weighted_par2"], score["mean_par2"]
