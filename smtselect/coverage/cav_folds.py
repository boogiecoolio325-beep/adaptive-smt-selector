"""Pool exactly one source-held prediction per original CAV single-engine benchmark."""

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
from threadpoolctl import threadpool_limits

from smtselect.data import digest
from smtselect.features import formula_input
from smtselect.study.data import put_json, read_table
from .serve import decide
from .single_features import DIR, ID_FIELDS
from .single_score import grade
from .single_train import PROGRAM_FOLDS, program_fold
from .temporal import origin


def summarize():
    inputs = {r["instance"]: r for r in read_table(DIR / "cav.csv.gz")}
    predictions, reference = [], []
    tested = set()
    folds = {}
    for i, name in enumerate(PROGRAM_FOLDS):
        path = DIR / name
        for filename, expected in json.loads((path / "freeze.json").read_text()).items():
            if digest(path / filename) != expected:
                raise ValueError("fold changed after freezing: " + name)
        training = read_table(path / "training.csv.gz")
        held = read_table(path / "predictions.csv.gz")
        keys = {r["instance"] for r in held}
        if len(keys) != len(held) or keys & tested or any(program_fold(k) != i for k in keys):
            raise ValueError("incorrect source-program partition")
        for field in ID_FIELDS:
            if {r[field] for r in held} & {r[field] for r in training}:
                raise ValueError("training and held-out fold share " + field)
            if any(r[field] != inputs[r["instance"]][field] for r in held):
                raise ValueError("input differs from the source benchmark")
        if any(program_fold(r["instance"]) == i for r in training):
            raise ValueError("a source program entered its own training fold")
        tested.update(keys)
        runs = read_table(path / "reference.csv.gz")
        report, _ = grade(held, runs, (300.0,))
        result = report["300"]
        folds[name] = {
            "instances": len(held),
            "training": len(training),
            "programs": len({origin(k) for k in keys}),
            "winner": json.loads((path / "validation.json").read_text())["winner"],
            "prediction": result["prediction"],
            "fixed": result["fixed"],
        }
        # Fitted cluster identifiers are local to a training fold.
        predictions.extend({k: v for k, v in r.items() if k != "cluster"} for r in held)
        reference.extend(runs)
    if tested != inputs.keys():
        raise ValueError("expected exactly one out-of-fold action for every historical formula")
    report, _ = grade(predictions, reference, (300.0,))
    put_json(DIR / "program_folds.json", dict(folds=folds, combined=report["300"]))
    print(report["300"]["prediction"], flush=True)


def initialize(path):
    global policy, native_threads
    native_threads = threadpool_limits(1)
    policy = joblib.load(path)


def check_file(task):
    path, expected_solver, expected_sha = task
    if hashlib.sha256(formula_input(path.read_bytes())[0]).hexdigest() != expected_sha:
        raise ValueError("different on-disk formula: " + str(path))
    result, transformed = decide(policy, path)
    if result["solver"] != expected_solver or transformed is not None:
        raise ValueError("on-disk and frozen decision differ: " + str(path))
    return expected_solver


def verify_files(root, workers, profiles, directory=DIR, control=False):
    folds = {}
    for name in profiles:
        path = directory / name
        lock = json.loads((path / "freeze.json").read_text())
        model = "baseline.joblib" if control else "model.joblib"
        field = "baseline_solver" if control else "solver"
        for f in (model, "predictions.csv.gz"):
            if digest(path / f) != lock[f]:
                raise ValueError("changed frozen file: " + f)
        rows = read_table(path / "predictions.csv.gz")
        tasks = ((root / r["instance"], r[field], r["formula_sha256"]) for r in rows)
        with ProcessPoolExecutor(workers, initializer=initialize, initargs=(path / model,)) as pool:
            choices = Counter(pool.map(check_file, tasks, chunksize=8))
        result = dict(
            instances=sum(choices.values()), choices=choices, freeze_sha256=digest(path / "freeze.json")
        )
        if name in PROGRAM_FOLDS:
            folds[name] = result
        else:
            filename = "control_online_verification.json" if control else "online_verification.json"
            put_json(path / filename, result)
        print(name, result["instances"], flush=True)
    if folds.keys() == set(PROGRAM_FOLDS):
        put_json(
            DIR / "program_folds_online.json",
            dict(folds=folds, matched=sum(r["instances"] for r in folds.values())),
        )


if __name__ == "__main__":
    from .transfer_data import bind_allocation

    bind_allocation()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify-files", type=Path, help="repeat every frozen decision on the original QF_NIA files")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--directory", type=Path, default=DIR)
    p.add_argument("--control", action="store_true", help="verify the separately fitted control model")
    p.add_argument("--source", nargs="+", default=[*PROGRAM_FOLDS, "single_program", "single_family"])
    args = p.parse_args()
    if args.verify_files:
        verify_files(args.verify_files, args.workers, args.source, args.directory, args.control)
    else:
        summarize()
