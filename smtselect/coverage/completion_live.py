"""Run exactly one frozen engine on the original host for every registered test formula."""

import argparse
import json
import os
from pathlib import Path

from smtselect.data import digest
from smtselect.study.data import put_json, read_table, writer
from .completion_data import DIR, HOSTS, verified_manifest
from .completion_score import COHORTS, require_seal
from .single_live import FIELDS, grade_live, measure_cohort
from .single_features import ID_FIELDS
from .standalone import SOLVERS
from .transfer_data import bind_allocation
from .transfer_inputs import measurements
from .transfer_score import check_rows, filter_runs, historical_answers


def decisions():
    path = require_seal()
    manifest = verified_manifest("test")
    rows = read_table(path / "predictions.csv.gz")
    check_rows(rows, manifest, (*ID_FIELDS, "cohort", "program"))
    lookup = {r["instance"]: r["node"] for r in manifest}
    return path, {host: [r for r in rows if lookup[r["instance"]] == host] for host in HOSTS}


def measure(shared, binaries, workers):
    path, hosts = decisions()
    host = os.uname().nodename
    measure_cohort(path, hosts[host], shared / "formulas", [str(binaries / s) for s in SOLVERS],
                   Path("/tmp/adaptive-smt-completion-live"), workers, path / "live" / host)


def score():
    path, hosts = decisions()
    completed, predictions = [], []
    for host, rows in hosts.items():
        directory = path / "live" / host
        machine = json.loads((directory / "live_machine.json").read_text())
        if machine["host"] != host or machine["freeze_sha256"] != digest(path / "freeze.json"):
            raise ValueError("different host or frozen model")
        records = read_table(directory / "live.csv.gz")
        check_rows(records, rows, ("solver",))
        if any(int(r["launched"]) != 1 for r in records):
            raise ValueError("each formula must launch exactly one engine")
        completed.extend(records)
        predictions.extend(rows)
    manifest = verified_manifest("test")
    reference = measurements(DIR / "test", HOSTS, manifest)
    known = historical_answers(manifest)
    live = {r["instance"]: r for r in completed}
    summaries = {}
    for name in (*COHORTS, "all_fresh"):
        rows = [r for r in predictions if name == "all_fresh" or r["cohort"] == name]
        summaries[name] = grade_live([live[r["instance"]] for r in rows],
                                     {r["instance"]: r["solver"] for r in rows}, filter_runs(reference, rows), known)
        print(name, summaries[name]["selector"], flush=True)
    with writer(path / "live.csv.gz", FIELDS) as out:
        out.writerows(sorted(completed, key=lambda r: r["instance"]))
    put_json(path / "live_results.json", summaries)


if __name__ == "__main__":
    bind_allocation()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("measure", "score"))
    parser.add_argument("--shared", type=Path)
    parser.add_argument("--binaries", type=Path)
    parser.add_argument("--workers", type=int, default=120)
    args = parser.parse_args()
    if args.action == "measure":
        measure(args.shared, args.binaries, args.workers)
    else:
        score()
