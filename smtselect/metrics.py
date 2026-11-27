"""Score solver choices under a common wall-clock budget."""

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from .data import LIMIT, SOLVERS


@dataclass
class Replay:
    solved: np.ndarray
    wall: np.ndarray
    par2: np.ndarray


def replay(wall, answered, choices, overhead=0.0, probe=None):
    """Replay one full solver, optionally preceded by a different short probe.

    A probe that reports unknown/OOM early releases the rest of its slice. A probe
    which is also the main choice runs once with the full remaining budget.
    """
    rows = np.arange(len(choices))
    spent = np.broadcast_to(np.minimum(overhead, LIMIT), (len(rows),)).copy().astype(float)
    early_success = np.zeros(len(rows), dtype=bool)
    if probe is not None:
        solver, cap = probe
        active = choices != solver
        window = np.minimum(cap, LIMIT - spent)
        early_success = active & answered[:, solver] & (wall[:, solver] <= window)
        spent += np.where(active, np.minimum(wall[:, solver], window), 0)
    remaining = LIMIT - spent
    selected_wall = wall[rows, choices]
    solved = early_success | (answered[rows, choices] & (selected_wall <= remaining))
    spent += np.where(early_success, 0, np.minimum(selected_wall, remaining))
    return Replay(solved, spent, np.where(solved, spent, 2 * LIMIT))


def observed_cost(wall, answered):
    return np.where(answered & (wall <= LIMIT), wall, 2 * LIMIT)


def performance(outcome):
    solved_wall = outcome.wall[outcome.solved]
    return {
        "solved": int(outcome.solved.sum()), "instances": len(outcome.wall),
        "solved_wall_s": float(solved_wall.sum()),
        "mean_solved_wall_s": float(solved_wall.mean()) if len(solved_wall) else None,
        "total_capped_wall_s": float(outcome.wall.sum()),
        "mean_par2_s": float(outcome.par2.mean()),
    }


def classification(cost, choices):
    # Ties have no unique correct class. All-unsolved instances are retained in PAR-2.
    eligible = ((cost == cost.min(axis=1, keepdims=True)).sum(axis=1) == 1) & (cost.min(axis=1) < 2 * LIMIT)
    labels = np.arange(len(SOLVERS))
    truth, pred = cost[eligible].argmin(axis=1), choices[eligible]
    return {
        "unique_winner_instances": int(eligible.sum()),
        "accuracy": float(accuracy_score(truth, pred)) if len(truth) else None,
        "macro_f1": float(f1_score(truth, pred, average="macro", labels=labels, zero_division=0)) if len(truth) else None,
        "confusion": confusion_matrix(truth, pred, labels=labels).tolist(),
    }
