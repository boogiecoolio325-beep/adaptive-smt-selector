"""Grade locked single choices against new full-budget three-engine measurements."""

import argparse
import json

from smtselect.data import digest
from smtselect.study.data import put_json, read_table, writer
from .completion_data import DIR, HOSTS, verified_manifest
from .completion_train import NAME
from .single_features import ID_FIELDS
from .single_score import align
from .standalone import LIMIT, SOLVERS, verify as verify_solvers
from .transfer_data import bind_allocation
from .transfer_inputs import measurements
from .transfer_score import check_rows, compare, filter_runs, historical_answers, paired_intervals

COHORTS = ("unseen_program", "new_query")


def locked():
    path = DIR / NAME
    for filename, expected in json.loads((path / "freeze.json").read_text()).items():
        if digest(path / filename) != expected:
            raise ValueError("changed frozen completion artifact " + filename)
    root = DIR.parents[2]
    for filename, expected in json.loads((path / "implementation.json").read_text()).items():
        if digest(root / filename) != expected:
            raise ValueError("changed training or serving implementation " + filename)
    return path


def seal():
    path = locked()
    for stage in ("development", "test"):
        verified_manifest(stage)
    put_json(DIR / "freeze.json", {
        "model": digest(path / "freeze.json"), "development": digest(DIR / "development_lock.json"),
        "test": digest(DIR / "test_lock.json"),
    })


def require_seal():
    path = locked()
    sealed = json.loads((DIR / "freeze.json").read_text())
    if sealed != {"model": digest(path / "freeze.json"), "development": digest(DIR / "development_lock.json"),
                  "test": digest(DIR / "test_lock.json")}:
        raise ValueError("changed sealed completion experiment")
    verified_manifest("test")
    verified_manifest("development")
    return path


def score():
    path = require_seal()
    verify_solvers()
    manifest = verified_manifest("test")
    rows = read_table(path / "predictions.csv.gz")
    check_rows(rows, manifest, (*ID_FIELDS, "cohort", "program"))
    refs = measurements(DIR / "test", HOSTS, manifest)
    align(rows, refs, historical_answers(manifest))
    reports, outcomes = {}, []
    for name in (*COHORTS, "all_fresh"):
        subset = [r for r in rows if name == "all_fresh" or r["cohort"] == name]
        report, details = compare(subset, filter_runs(refs, subset), LIMIT)
        report["programs"] = len({r["program"] for r in subset})
        report["paired_program_intervals"] = paired_intervals(details)
        reports[name] = report
        if name != "all_fresh":
            outcomes.extend(details)
        print(name, report["prediction"], "control", report["control"]["solved"], flush=True)
    put_json(DIR / "results.json", reports)
    with writer(DIR / "outcomes.csv.gz", list(outcomes[0])) as out:
        out.writerows(outcomes)


def promotion(result):
    return result["prediction"]["solved"] > max(result["control"]["solved"],
                                              *(result["fixed"][s]["solved"] for s in SOLVERS))


def release():
    path = require_seal()
    result = json.loads((DIR / "results.json").read_text())["all_fresh"]
    put_json(DIR / "release.json", dict(promoted=promotion(result), profile=NAME,
             model_sha256=digest(path / "model.joblib"), results_sha256=digest(DIR / "results.json"),
             freeze_sha256=digest(DIR / "freeze.json"), coverage=result["prediction"], control=result["control"],
             fixed=result["fixed"]))


if __name__ == "__main__":
    bind_allocation()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("seal", "score", "release"))
    globals()[parser.parse_args().action]()
