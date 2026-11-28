"""Select one SMT solver for each single-query QF_NIA input."""

import argparse
import json
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import joblib
import z3
from threadpoolctl import threadpool_limits

from .study.legacy_plan import read_fixed_plan as read_fixed_plan, select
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
TRANSFER_NAMES = ("structure_primary", "structure_single_family", *(f"structure_cav_fold{i}" for i in range(4)))
COVERAGE_GROUPS["transfer"] = tuple(
    n for n in TRANSFER_NAMES if (DEFAULT_MODEL.parents[1] / "studies/coverage/transfer" / n / "model.joblib").is_file()
)
if (DEFAULT_MODEL.parents[1] / "studies/coverage/conditional/conditional_holdout/model.joblib").is_file():
    COVERAGE_GROUPS["conditional"] = ("conditional_holdout",)
if (DEFAULT_MODEL.parents[1] / "studies/coverage/family_transfer/family_transfer300/model.joblib").is_file():
    COVERAGE_GROUPS["family_transfer"] = ("family_transfer300",)
if (DEFAULT_MODEL.parents[1] / "studies/coverage/completion/completion_primary/model.joblib").is_file():
    COVERAGE_GROUPS["completion"] = ("completion_primary",)
COVERAGE_DIRS = {name: folder for folder, entries in COVERAGE_GROUPS.items() for name in entries}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+", metavar="INSTANCE.smt2")
    policies = parser.add_mutually_exclusive_group()
    policies.add_argument("--model", type=Path)
    policies.add_argument("--fixed-plan", type=Path, help=argparse.SUPPRESS)
    policies.add_argument("--fastest", choices=("comp22","comp23","comp24","cav25","local","panel"),
                          help="predict one fastest solver after formula normalization")
    policies.add_argument("--coverage", choices=("primary", "unseen_program", *COVERAGE_DIRS),
                          help="choose exactly one solver to maximize solved-union coverage")
    parser.add_argument("--routing", choices=("cluster","cluster_only","selected","normalized_direct","raw_direct",
                                              "paper_pwc","paper_ehm","paper_cluster","small_tree","local255","majority"),
                        help="fastest-classifier routing; defaults to the development-selected cluster model")
    schedules = parser.add_mutually_exclusive_group()
    schedules.add_argument("--plan", action="store_true", help=argparse.SUPPRESS)
    schedules.add_argument("--joint-plan", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--run", type=Path, metavar="COMMANDS.json",
                        help="run the single selected solver using the local command table")
    args = parser.parse_args()
    if args.fixed_plan or args.plan or args.joint_plan:
        parser.error("the selector returns exactly one solver per input. Inspect archived schedules with smtselect.study.legacy_plan")
    if not any((args.coverage, args.fastest, args.model)):
        args.coverage = "primary"
    if args.routing and not args.fastest:
        parser.error("--routing requires --fastest")
    if args.coverage:
        from .coverage.serve import decide as cover
        if args.coverage in ("primary", "unseen_program"):
            from .coverage.deployment import serving_profile
            try:
                args.coverage = serving_profile(args.coverage, DEFAULT_MODEL.parents[1] / "studies/coverage")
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
        if bundle.get("graph_context"):
            from .coverage.context_graph import function
            function()
        budget = bundle["limit_s"]
    elif args.fastest:
        from .fastest.serve import decide
        path = DEFAULT_MODEL.parents[1] / "studies/fastest" / args.fastest / "model.joblib"
        bundle = joblib.load(path)
        if args.routing and args.routing not in bundle["routes"]:
            parser.error(f"available routes for {args.fastest}: {', '.join(bundle['routes'])}")
        budget = bundle["limit_s"]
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
                else:
                    result = select(bundle, path)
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
