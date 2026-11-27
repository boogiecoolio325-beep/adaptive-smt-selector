"""Execute once on the same host as the corresponding independent reference measurements."""

import argparse
import json
import os
from pathlib import Path

from smtselect.data import digest
from smtselect.study.data import put_json, read_table, writer
from .context_train import PRIMARY
from .single_features import DIR as SINGLE
from .single_live import FIELDS, grade_live, measure_cohort
from .single_score import known_answers
from .standalone import DIR as STRICT, SOLVERS, verify
from .transfer_data import DIR, HOSTS, TEST, SESSIONS, bind_allocation
from .transfer_inputs import measurements
from .transfer_score import COHORTS, check_rows, filter_runs, historical_answers, require_seal, verified_manifest


def by_host():
    verify()
    require_seal("primary", (PRIMARY,))
    rows = read_table(DIR / PRIMARY / "predictions.csv.gz")
    manifest = [r for k in (TEST, SESSIONS) for r in verified_manifest(k)]
    check_rows([r for r in rows if r["cohort"] != "published_2026"], manifest, ("formula_sha256", "cohort"))
    later = read_table(STRICT / "predictions.csv.gz")
    check_rows([r for r in rows if r["cohort"] == "published_2026"], later, ("formula_sha256",))
    original_host = json.loads((SINGLE / "window_temporal/live_machine.json").read_text())["host"]
    lookup = {r["instance"]: r["node"] for r in manifest}
    lookup.update({r["instance"]: original_host for r in later})
    if set(lookup.values()) - set(HOSTS):
        raise ValueError("unknown reference host")
    return {n: [r for r in rows if lookup[r["instance"]] == n] for n in HOSTS}


def measure(formulas, binaries, cache, workers):
    host = os.uname().nodename
    rows = by_host()[host]
    path = DIR / PRIMARY
    measure_cohort(path, rows, formulas, [str(binaries / s) for s in SOLVERS], cache, workers, path / "live" / host)


def score():
    held = by_host()
    path = DIR / PRIMARY
    complete, decisions = [], []
    for host, rows in held.items():
        dest = path / "live" / host
        machine = json.loads((dest / "live_machine.json").read_text())
        if machine["host"] != host or machine["freeze_sha256"] != digest(path / "freeze.json"):
            raise ValueError("incorrect measurement host or model")
        completed = read_table(dest / "live.csv.gz")
        check_rows(completed, rows, ("solver",))
        if any(int(r["launched"]) != 1 for r in completed):
            raise ValueError("expected exactly one launch per measured formula")
        complete.extend(completed)
        decisions.extend(rows)
    prev = read_table(STRICT / "reference.csv.gz")
    refs = [r for st in (TEST, SESSIONS) for r in measurements(DIR / st, HOSTS, verified_manifest(st))]
    historical = historical_answers(verified_manifest(TEST))
    published = known_answers()
    live = {r["instance"]: r for r in complete}
    summary = {}
    for name in (*COHORTS, "all_fresh"):
        previous = name == "published_2026"
        pred = [r for r in decisions if r["cohort"] == name or (name == "all_fresh" and r["cohort"] != "published_2026")]
        executions = [live[r["instance"]] for r in pred]
        summary[name] = grade_live(executions, {r["instance"]: r["solver"] for r in pred},
                                   filter_runs(prev if previous else refs, pred),
                                   published if previous else historical)
    with writer(path / "live.csv.gz", FIELDS) as out:
        out.writerows(sorted(complete, key=lambda r: r["instance"]))
    put_json(path / "live_results.json", summary)
    for name, result in summary.items():
        print(name, result["selector"], flush=True)


if __name__ == "__main__":
    bind_allocation()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("measure", "score"))
    p.add_argument("--formulas", type=Path)
    p.add_argument("--binaries", type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--workers", type=int, default=120)
    a = p.parse_args()
    if a.action == "measure":
        measure(a.formulas, a.binaries, a.cache, a.workers)
    else:
        score()
