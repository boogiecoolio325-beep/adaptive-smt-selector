"""Fit three conditional disagreement models using only source-held historical targets."""

import argparse
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .pair_gate import PairGate, fit, route
from .window_train import freeze_policy, group_weights, prepare_training

PROFILES = ("pair_gate_temporal", "pair_gate_cold")
METHODS = ("extra", "boost")
WEIGHTS = (1.0, 0.5, 0.0)
THRESHOLDS = (0.5, 0.4, 0.6, 1.0)


def fit_heads(kind, local, old, train, aux, long_needed=True, early_sources=(False, True)):
    full = train[local.limits[train] == 1200]
    long = None
    if long_needed:
        long = fit(kind, local.z[full], local.t[full] <= 1200, group_weights(local.groups[full]))
    early = {}
    for use_old in early_sources:
        z, y, w = local.z[train], local.t[train] <= 300, group_weights(local.groups[train])
        if use_old and len(aux):
            prior_w = group_weights(old.groups[aux]) * (0.5 * len(train) / len(aux))
            z = np.vstack((z, old.z[aux]))
            y = np.vstack((y, old.t[aux] <= 300))
            w = np.r_[w, prior_w]
        early[use_old] = fit(kind, z, y, w)
    return long, early


def train(profile, cache):
    local, old, test, added, latency, long_rows, folds, fixed = prepare_training(profile, cache, True)
    scores = {}
    for kind in METHODS:
        for tr, aux, val in folds:
            long, early = fit_heads(kind, local, old, tr, aux)
            late_scores = long.predict(local.z[val])
            early_scores = {use: h.predict(local.z[val]) for use, h in early.items()}
            for weight in WEIGHTS:
                for use_old in ((False,) if weight == 1.0 else (False, True)):
                    mixed = weight * late_scores + (1.0 - weight) * early_scores[use_old]
                    for cutoff in THRESHOLDS:
                        key = (kind, weight, use_old, cutoff)
                        choice = route(mixed, cutoff)
                        hits = (local.t[val, choice] <= 1200).sum()
                        scores[key] = scores.get(key, 0) + int(hits)
    winner = max(scores, key=scores.get)
    kind, weight, use_old, cutoff = winner
    long, early = fit_heads(
        kind, local, old, np.arange(len(local)), np.arange(len(old)),
        long_needed=weight > 0, early_sources=(use_old,) if weight < 1 else (),
    )
    policy = PairGate(long, early.get(use_old), weight, cutoff)
    name = f"{kind}/pair_gate/long{weight:g}/historical{int(use_old)}/threshold{cutoff:g}"
    freeze_policy(
        profile, name, policy, winner, scores, ["method", "full_budget_weight", "use_archive", "cvc5_threshold"],
        local, test, added, latency, long_rows, fixed,
    )
    print(profile, winner, scores[winner], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", choices=PROFILES, required=True)
    p.add_argument("--cache", type=Path, help="read the original CAV logs in place of the bundled reference rows")
    args = p.parse_args()
    with threadpool_limits(1):
        train(args.source, args.cache)
