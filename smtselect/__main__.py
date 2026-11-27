"""Select one SMT solver for each single-query QF_NIA input."""

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import z3
from threadpoolctl import threadpool_limits

from .features import extract
from .runner import execute, load_commands

DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "artifacts/selector.joblib"
COVERAGE_GROUPS = {
    "": ("comp22", "comp23", "comp24", "cav25", "local", "panel", "rewrite", "algebra"),
    "single": ("single_family", "single_program", "single_temporal", "single_cold",
               "cav_fold0", "cav_fold1", "cav_fold2", "cav_fold3",
               "matched300", "matched1200", "matched300_cold", "matched1200_cold",
               "window_temporal", "window_cold", "incidence_temporal", "incidence_cold",
               "pair_gate_temporal", "pair_gate_cold"),
    "official": ("family25", "cross26", "temporal26", "program26"),
    "motifs": ("graph25", "graph26", "rolling26"),
    "multitask": ("neural25", "neural26", "neural_program26"),
    "scrambled": ("order25", "order26", "order_program26"),
    "robust": ("robust25", "robust26", "robust_local"),
}
COVERAGE_DIRS = {name: folder for folder, entries in COVERAGE_GROUPS.items() for name in entries}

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
    policies = parser.add_mutually_exclusive_group()
    policies.add_argument("--model", type=Path)
    policies.add_argument("--fixed-plan", type=Path, help="use a published fixed schedule with no feature extraction")
    policies.add_argument("--fastest", choices=("comp22","comp23","comp24","cav25","local","panel"),
                          help="predict one fastest solver after formula normalization")
    policies.add_argument("--coverage", choices=("primary", "unseen_program", *COVERAGE_DIRS),
                          help="choose exactly one solver to maximize solved-union coverage")
    parser.add_argument("--routing", choices=("cluster","cluster_only","selected","normalized_direct","raw_direct",
                                              "paper_pwc","paper_ehm","paper_cluster","small_tree","local255","majority"),
                        help="fastest-classifier routing; defaults to the development-selected cluster model")
    schedules = parser.add_mutually_exclusive_group()
    schedules.add_argument("--plan", action="store_true", help="include the schedule selected on development data")
    schedules.add_argument("--joint-plan", action="store_true", help="use the separately fitted model of the full schedule")
    parser.add_argument("--run", type=Path, metavar="COMMANDS.json",
                        help="run the single selected solver using the local command table")
    args = parser.parse_args()
    if args.run and (args.fixed_plan or args.plan or args.joint_plan):
        parser.error("live solving starts exactly one solver; schedule output is available for historical replay")
    if not any((args.coverage,args.fastest,args.model,args.fixed_plan,args.plan,args.joint_plan)):
        args.coverage = "temporal26"
    if args.fixed_plan and (args.plan or args.joint_plan):
        parser.error("choose either a fixed plan or model-based scheduling")
    if args.fastest and (args.plan or args.joint_plan):
        parser.error("fastest prediction selects exactly one solver")
    if args.coverage and (args.plan or args.joint_plan):
        parser.error("coverage selection accepts one solver per input")
    if args.routing and not args.fastest:
        parser.error("--routing requires --fastest")
    fixed = bundle = None
    if args.coverage:
        from .coverage.serve import decide as cover
        if args.coverage in ("primary", "unseen_program"):
            from .coverage.deployment import deployed_profile
            try:
                args.coverage = deployed_profile(args.coverage, DEFAULT_MODEL.parents[1] / "studies/coverage/single")
            except (OSError, ValueError) as exc:
                parser.error(str(exc))
        directory = DEFAULT_MODEL.parents[1] / "studies/coverage" / COVERAGE_DIRS[args.coverage]
        bundle = joblib.load(directory / args.coverage / "model.joblib")
        uses_geometry = (
            (args.coverage == "rewrite" and bundle["action"].mode != "canonical_fixed")
            or args.coverage == "algebra" or bundle.get("enriched", False)
            or ("robust" in bundle and bundle["robust"].kind != "fixed")
        )
        if uses_geometry:
            from .coverage.rewrite import library
            library()
        if "motif_rule" in bundle and bundle["motif_rule"].kind != "fixed":
            from .coverage.motifs import count_function
            count_function()
        if (("neural" in bundle and bundle["neural"].mode != "fixed") or
                ("single" in bundle and bundle["single"].kind != "fixed")):
            from .coverage.motifs import count_function
            from .coverage.rewrite import library
            count_function()
            library()
        if bundle.get("incidence") and bundle["single"].kind != "fixed":
            from .coverage.incidence import function
            function()
        budget = bundle["limit_s"]
    elif args.fastest:
        from .fastest.serve import decide
        path = DEFAULT_MODEL.parents[1] / "studies/fastest" / args.fastest / "model.joblib"
        bundle = joblib.load(path)
        if args.routing and args.routing not in bundle["routes"]:
            parser.error(f"available routes for {args.fastest}: {', '.join(bundle['routes'])}")
        budget = bundle["limit_s"]
    elif args.fixed_plan:
        try:
            fixed = read_fixed_plan(args.fixed_plan)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        budget = fixed["total_budget_s"]
    else:
        bundle = joblib.load(args.model or DEFAULT_MODEL)
        if bundle["format"] != 1:
            parser.error("unsupported model format")
        budget = bundle["limit_s"]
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
                if args.coverage:
                    result, normalized = cover(bundle,path)
                elif args.fastest:
                    result, normalized = decide(bundle, path, args.routing or "cluster")
                elif fixed is None:
                    result = select(bundle, path, args.plan, args.joint_plan)
                else:
                    if not path.is_file():
                        raise ValueError("input file not found")
                    result = dict(input=str(path), **fixed)
                if commands is not None:
                    stages = [{"solver": result["solver"], "max_wall_s": "remaining"}]
                    if (args.fastest or args.coverage) and bundle["normalized_solver_input"]:
                        with tempfile.NamedTemporaryFile(suffix=".smt2") as tmp:
                            tmp.write(normalized)
                            tmp.flush()
                            result["run"] = execute(stages, commands, Path(tmp.name), start, budget)
                    else:
                        result["run"] = execute(stages, commands, path, start, budget)
                print(json.dumps(result, ensure_ascii=False), flush=True)
            except (OSError, ValueError, z3.Z3Exception) as exc:
                print(f"{path}: {exc}", file=sys.stderr)
                failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
