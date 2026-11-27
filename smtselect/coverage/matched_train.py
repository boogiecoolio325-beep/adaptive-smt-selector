"""Compare matched-version predictors learned at each fully observed development cutoff."""

import argparse
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from smtselect.study.data import read_table
from . import matched
from .single_features import DIR
from .single_score import align
from .single_train import isolated, save_policy

PROFILES = ("matched300", "matched1200", "matched300_cold", "matched1200_cold")


def train(profile, workers):
    cap = 1200.0 if "1200" in profile else 300.0
    cutoff = {r["instance"]: float(r["budget_s"]) for r in read_table(matched.DIR / "training_inputs.csv.gz")}
    rows = read_table(DIR / "matched.csv.gz")
    test = read_table(DIR / "later.csv.gz")
    dev = isolated(
        [r for r in rows if cutoff[r["instance"]] >= cap],
        test,
        "single_cold" if profile.endswith("_cold") else None,
    )
    index = {r["instance"]: i for i, r in enumerate(rows)}
    ids = {r["instance"] for r in dev}
    runs = [
        r
        for node in ("node4", "node5")
        for r in read_table(matched.DIR / node / "reference.csv.gz")
        if r["instance"] in ids
    ]
    rt = align(dev, runs)
    hx = np.load(DIR / "matched.npz")["counts"][[index[r["instance"]] for r in dev]]
    ht = np.load(DIR / "later.npz")["counts"]
    save_policy(profile, dev, test, hx, ht, rt, workers, cap, np.full(len(dev), cap))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", nargs="+", choices=PROFILES, default=list(PROFILES))
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    with threadpool_limits(1):
        for profile in a.source:
            train(profile, a.workers)
