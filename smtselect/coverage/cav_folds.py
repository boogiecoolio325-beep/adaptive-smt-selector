"""Pool exactly one source-held prediction per original CAV single-engine benchmark."""

import json

from smtselect.data import digest
from smtselect.study.data import put_json, read_table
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


if __name__ == "__main__":
    summarize()
