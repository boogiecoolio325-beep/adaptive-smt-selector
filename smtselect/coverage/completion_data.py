"""Register new full-budget development and untouched single-choice test measurements."""

import argparse
import json
import os
from pathlib import Path

from smtselect.data import digest
from smtselect.study.data import put_json, read_table, writer
from .matched import ordered_key
from .single_features import DIR as SINGLE, ID_FIELDS
from .standalone import DIR as STRICT, LIMIT, SOLVERS, measure_reference
from .transfer_data import (
    DIR as TRANSFER, FIELDS, HOSTS, bind_allocation, disjoint, program_id, retain, signatures,
)

DIR = SINGLE.parent / "completion"
STAGES = ("development", "test")
SOURCES = (SINGLE / "matched.csv.gz", SINGLE / "later.csv.gz",
           TRANSFER / "development.csv.gz", TRANSFER / "archive_test.csv.gz")


def verified_manifest(stage):
    for name, expected in json.loads((DIR / (stage + "_lock.json")).read_text()).items():
        if digest(DIR / name) != expected:
            raise ValueError("changed registered completion input " + name)
    return read_table(DIR / (stage + ".csv.gz"))


def register(stage, rows, hosts):
    for i, row in enumerate(sorted(rows, key=lambda r: ordered_key(r["instance"], "completion-v1/host/" + stage))):
        row.update(budget_s=LIMIT, node=hosts[i % len(hosts)])
    path = DIR / (stage + ".csv.gz")
    with writer(path, FIELDS) as out:
        out.writerows(sorted(rows, key=lambda r: r["instance"]))
    put_json(DIR / (stage + "_lock.json"),
             {f.name: digest(f) for f in (path, DIR / "PROTOCOL.md", DIR / "sources.json")})


def prepare(formulas, shared):
    if any((DIR / (s + "_lock.json")).exists() for s in STAGES):
        raise ValueError("completion inputs have already been registered")
    prior = [r for p in SOURCES for r in read_table(p)]
    forbidden = signatures(prior)
    pool = []
    for row in sorted(read_table(SINGLE / "cav.csv.gz"),
                      key=lambda r: ordered_key(r["instance"], "completion-v1/unique")):
        if disjoint(row, forbidden):
            pool.append(row)
            for key, values in zip(ID_FIELDS, forbidden):
                values.add(row[key])
    programs = sorted({program_id(r["instance"]) for r in pool},
                      key=lambda k: ordered_key(k, "completion-v1/held-programs"))
    reserved = set(programs[:len(programs) // 4])
    cold = [r for r in pool if program_id(r["instance"]) in reserved]
    remaining = sorted((r for r in pool if program_id(r["instance"]) not in reserved),
                       key=lambda r: ordered_key(r["instance"], "completion-v1/remaining"))
    warm, development = remaining[:2048], remaining[2048:6144]
    if len(warm) != 2048 or len(development) != 4096 or not cold:
        raise ValueError("insufficient unique formulas for registered samples")

    def entries(rows, cohort):
        return [{**{k: r[k] for k in ID_FIELDS}, "cohort": cohort,
                 "program": program_id(r["instance"])} for r in rows]

    test = entries(cold, "unseen_program") + entries(warm, "new_query")
    dev = entries(development, "development")
    retain(test + dev, formulas, shared / "formulas")
    put_json(DIR / "sources.json", {
        "selection_sources": {str(p.relative_to(DIR.parents[2])): digest(p)
                              for p in (*SOURCES, SINGLE / "cav.csv.gz")},
        "solver_configuration_sha256": digest(STRICT / "commands.json"),
        "unique_unmeasured": len(pool), "remaining_programs": len(programs),
        "held_programs": len(reserved), "unseen_program": len(cold),
        "new_query": len(warm), "development": len(dev),
    })
    register("development", dev, HOSTS[:2])
    register("test", test, HOSTS)
    print("development", len(dev), "test", len(test), "held programs", len(reserved), flush=True)


def measure(stage, shared, binaries, workers):
    bind_allocation()
    host = os.uname().nodename
    rows = [r for r in verified_manifest(stage) if r["node"] == host]
    if not rows:
        raise ValueError("no registered measurements on " + host)
    identity = digest(DIR / (stage + "_lock.json"))
    config = json.loads((STRICT / "commands.json").read_text())
    if digest(STRICT / "commands.json") != json.loads((DIR / "sources.json").read_text())["solver_configuration_sha256"]:
        raise ValueError("different solver configurations")
    measure_reference(rows, shared / "formulas", [str((binaries / s).resolve()) for s in SOLVERS],
                      Path("/tmp") / ("adaptive-smt-completion-" + identity[:16]), workers,
                      DIR / stage / host, identity, config)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "measure"))
    p.add_argument("--stage", choices=STAGES, default="development")
    p.add_argument("--formulas", type=Path)
    p.add_argument("--shared", type=Path, required=True)
    p.add_argument("--binaries", type=Path)
    p.add_argument("--workers", type=int, default=120)
    a = p.parse_args()
    if a.action == "prepare":
        prepare(a.formulas, a.shared)
    else:
        measure(a.stage, a.shared, a.binaries, a.workers)
