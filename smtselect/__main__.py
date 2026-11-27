"""Rank SMT-COMP solver configurations for one or more QF_NIA files."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import z3
from threadpoolctl import threadpool_limits

from .features import extract

DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "artifacts/selector.joblib"


def select(bundle, path, plan=False):
    start = perf_counter()
    features, _ = extract(path)
    model = bundle["model"]
    x = np.array([[features[name] for name in model.features]])
    parsed = perf_counter()
    costs = model.costs(x)[0]
    ranking = np.argsort(costs, kind="stable")
    names = bundle["solvers"]
    solver = names[ranking[0]]
    result = {
        "input": str(path), "solver": solver, "model": model.name,
        "ranking": [{"solver": names[i], "predicted_par2_s": round(float(costs[i]), 3)}
                    for i in ranking],
        "feature_s": round(parsed - start, 6), "inference_s": round(perf_counter() - parsed, 6),
    }
    if plan:
        stages = []
        probe = bundle["probe"]
        if probe is not None and probe[0] != ranking[0]:
            stages.append({"solver": names[probe[0]], "max_wall_s": probe[1]})
        stages.append({"solver": solver, "max_wall_s": "remaining"})
        result.update(total_budget_s=bundle["limit_s"], stages=stages)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+", metavar="INSTANCE.smt2")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--plan", action="store_true", help="include the validated short-probe schedule")
    args = parser.parse_args()
    bundle = joblib.load(args.model)
    if bundle["format"] != 1:
        parser.error("unsupported model format")
    failed = False
    with threadpool_limits(limits=1):
        for path in args.files:
            try:
                print(json.dumps(select(bundle, path, args.plan), ensure_ascii=False), flush=True)
            except (OSError, ValueError, z3.Z3Exception) as exc:
                print(f"{path}: {exc}", file=sys.stderr)
                failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
