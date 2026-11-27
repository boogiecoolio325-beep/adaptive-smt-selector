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
from .runner import execute, load_commands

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
        main = ranking[0]
        prefix = bundle.get("prefix")
        if prefix is None:
            probe = bundle.get("probe")
            prefix = [] if probe is None else [probe]
        if bundle.get("use_joint"):
            schedule = bundle["schedule_model"]
            main, prefix = schedule.plans[schedule.choose(x)[0]]
        for index, duration in prefix:
            if index != main:
                stages.append({"solver": names[index], "max_wall_s": duration})
        stages.append({"solver": names[main], "max_wall_s": "remaining"})
        result.update(total_budget_s=bundle["limit_s"], stages=stages, plan_main=names[main],
                      inference_s=round(perf_counter() - parsed, 6))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+", metavar="INSTANCE.smt2")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--plan", action="store_true", help="include the validated short-probe schedule")
    parser.add_argument("--run", type=Path, metavar="COMMANDS.json",
                        help="execute the selected configuration(s) using local binaries")
    args = parser.parse_args()
    bundle = joblib.load(args.model)
    if bundle["format"] != 1:
        parser.error("unsupported model format")
    commands = None
    if args.run:
        try:
            commands = load_commands(args.run, json.loads(args.run.read_text()))
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    failed = False
    with threadpool_limits(limits=1):
        for path in args.files:
            try:
                start = perf_counter()
                result = select(bundle, path, args.plan)
                if commands is not None:
                    stages = result.get("stages", [{"solver": result["solver"], "max_wall_s": "remaining"}])
                    result["run"] = execute(stages, commands, path, start, bundle["limit_s"])
                print(json.dumps(result, ensure_ascii=False), flush=True)
            except (OSError, ValueError, z3.Z3Exception) as exc:
                print(f"{path}: {exc}", file=sys.stderr)
                failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
