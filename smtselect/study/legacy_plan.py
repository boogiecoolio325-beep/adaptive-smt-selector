"""Inspect the fixed and learned schedules recorded in the original cost study."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import z3
from threadpoolctl import threadpool_limits

from smtselect.features import extract

def read_fixed_plan(path):
    plan = json.loads(path.read_text())
    if not isinstance(plan, dict):
        raise ValueError("expected a fixed plan object")
    stages, budget = plan.get("stages"), plan.get("total_budget_s")
    if not isinstance(budget, (int, float)) or not math.isfinite(budget) or budget <= 0:
        raise ValueError("expected a positive time budget")
    if not isinstance(stages, list) or not stages:
        raise ValueError("a fixed plan must have at least one stage")
    seen = set()
    for i, stage in enumerate(stages):
        if not isinstance(stage, dict):
            raise ValueError("invalid fixed stage")
        s, cap = stage.get("solver"), stage.get("max_wall_s")
        if not isinstance(s, str) or not s or s in seen:
            raise ValueError("each stage needs a distinct solver")
        seen.add(s)
        if i == len(stages) - 1:
            if cap != "remaining":
                raise ValueError("the last stage must use the remaining budget")
        elif not isinstance(cap, (int, float)) or not math.isfinite(cap) or cap <= 0:
            raise ValueError("each probe needs a positive duration")
    return {"solver": stages[-1]["solver"], "plan_main": stages[-1]["solver"], "schedule_policy": "fixed",
            "total_budget_s": budget, "stages": stages}


def select(bundle, path, plan=False, joint=False):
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
    if plan or joint:
        stages = []
        main = ranking[0]
        prefix = bundle.get("prefix")
        if prefix is None:
            probe = bundle.get("probe")
            prefix = [] if probe is None else [probe]
        use_joint = joint or bundle.get("use_joint", False)
        if use_joint:
            schedule = bundle.get("schedule_model")
            if schedule is None:
                raise ValueError("this model does not include a jointly learned schedule")
            main, prefix = schedule.plans[schedule.choose(x)[0]]
        for index, duration in prefix:
            if index != main:
                stages.append({"solver": names[index], "max_wall_s": duration})
        stages.append({"solver": names[main], "max_wall_s": "remaining"})
        result.update(total_budget_s=bundle["limit_s"], stages=stages, plan_main=names[main],
                      schedule_policy="joint" if use_joint else "single_with_probes",
                      inference_s=round(perf_counter() - parsed, 6))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+", metavar="INSTANCE.smt2")
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--model", type=Path, default=Path("artifacts/selector.joblib"))
    sources.add_argument("--fixed-plan", type=Path)
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--plan", action="store_true")
    flags.add_argument("--joint-plan", action="store_true")
    args = parser.parse_args()
    if args.fixed_plan and (args.plan or args.joint_plan):
        parser.error("choose a fixed or learned historical schedule")
    try:
        plan = read_fixed_plan(args.fixed_plan) if args.fixed_plan else None
        bundle = None if plan else joblib.load(args.model)
        with threadpool_limits(1):
            for path in args.files:
                if not path.is_file():
                    raise ValueError("input file not found: " + str(path))
                result = dict(input=str(path), **plan) if plan else select(bundle, path, args.plan, args.joint_plan)
                print(json.dumps(result, ensure_ascii=False))
    except (OSError, ValueError, z3.Z3Exception) as exc:
        parser.exit(1, str(exc) + "\n")


if __name__ == "__main__":
    main()
