"""Register source-held inputs and collect expensive labels independently of fitting."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import shutil
from pathlib import Path

from smtselect.data import digest
from smtselect.features import formula_input
from smtselect.study.data import read_table, writer, put_json
from .matched import balanced, ordered_key
from .single_features import DIR as SINGLE, ID_FIELDS
from .standalone import DIR as STRICT, SOLVERS, LIMIT, measure_reference
from .temporal import origin
from .window_train import historical_times

DIR = SINGLE.parent / "transfer"
DEV = "development"
TEST = "archive_test"
SESSIONS = "session_test"
HOSTS = ("node4", "node5", "server")
FIELDS = (*ID_FIELDS, "cohort", "program", "budget_s", "node")


def bind_allocation():
    """The three measurement hosts expose all cores even for a partially allocated Slurm job."""
    job = os.environ.get("SLURM_JOB_ID")
    if not job or os.uname().nodename not in HOSTS or os.environ.get("SLURM_JOB_NUM_NODES", "1") != "1":
        return
    description = subprocess.check_output(["scontrol", "show", "job", "-d", job], text=True, timeout=20)
    values = re.findall(r"^\s*Nodes=\S+\s+CPU_IDs=([0-9,-]+)(?=\s|$)", description, re.MULTILINE)
    if len(values) != 1:
        raise ValueError("could not read this single-node job's assigned CPU IDs")
    assigned = set()
    for span in values[0].split(","):
        start, _, end = span.partition("-")
        assigned.update(range(int(start), int(end or start) + 1))
    usable = os.sched_getaffinity(0) & assigned
    if not usable:
        raise ValueError("process affinity excludes all cores assigned by Slurm")
    os.sched_setaffinity(0, usable)


def program_id(key):
    if key.startswith("20260619-elster/"):
        parent, _, name = key.rpartition("/")
        if "/" in parent and name.endswith(".smt2") and name.startswith("q") and name[1:-5].isdigit():
            return parent + ".smt2"
        return key
    return origin(key)


def signatures(rows):
    return [{r[k] for r in rows} for k in ID_FIELDS]


def disjoint(row, forbidden):
    return all(row[k] not in values for k, values in zip(ID_FIELDS, forbidden))


def register(stage, entries, hosts):
    entries.sort(key=lambda r: ordered_key(r["instance"], "transfer-v1/host/" + stage))
    for i, r in enumerate(entries):
        r.update(budget_s=LIMIT, node=hosts[i % len(hosts)])
    manifest = DIR / (stage + ".csv.gz")
    with writer(manifest, FIELDS) as out:
        out.writerows(sorted(entries, key=lambda r: r["instance"]))
    put_json(DIR / (stage + "_lock.json"), {f.name: digest(f) for f in (manifest, DIR / "PROTOCOL.md")})


def archive_entry(row, cohort):
    return {**{k: row[k] for k in ID_FIELDS}, "cohort": cohort, "program": origin(row["instance"])}


def retain(entries, source, dest):
    for row in entries:
        key = row["instance"]
        src = source / key
        if hashlib.sha256(formula_input(src.read_bytes())[0]).hexdigest() != row["formula_sha256"]:
            raise ValueError(f"different original formula {key}")
        target = dest / key
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, target)


def prepare_archive(cav, shared):
    historical = read_table(SINGLE / "cav.csv.gz")
    prior = read_table(SINGLE / "matched.csv.gz") + read_table(SINGLE / "later.csv.gz")
    forbidden = signatures(prior)
    known_programs = {origin(r["instance"]) for r in prior}
    unseen = [r for r in historical if disjoint(r, forbidden)]
    cold = [r for r in unseen if origin(r["instance"]) not in known_programs]
    warm_pool = [r for r in unseen if origin(r["instance"]) in known_programs]
    warm = sorted(warm_pool, key=lambda r: ordered_key(r["instance"], "transfer-v1/warm"))[:1024]
    held = [archive_entry(r, "unseen_program") for r in cold] + [archive_entry(r, "new_query") for r in warm]
    # A uniqueness check inside development also excludes all previously measured and test signatures.
    forbidden = signatures(prior + cold + warm)
    options = []
    for row in sorted(warm_pool, key=lambda r: ordered_key(r["instance"], "transfer-v1/dedup")):
        if disjoint(row, forbidden):
            options.append(row)
            for k, values in zip(ID_FIELDS, forbidden):
                values.add(row[k])
    uniform = sorted(options, key=lambda r: ordered_key(r["instance"], "transfer-v1/uniform"))[:1024]
    taken = {r["instance"] for r in uniform}
    others = [r for r in options if r["instance"] not in taken]
    # Only eligible historical training rows receive CAV labels here.
    times = historical_times(others)
    for row, ok in zip(others, times <= 300):
        row["family"] = row["instance"].split("/")[0]
        row["historical_mask"] = "".join(str(int(flag)) for flag in ok)
    diverse = balanced(others, 1024, "transfer-v1/diverse")
    dev = ([archive_entry(r, "uniform") for r in uniform] +
           [archive_entry(r, "historical_diversity") for r in diverse])
    if len(dev) != 2048 or len(warm) != 1024 or not cold:
        raise ValueError("incomplete registered sample")
    retain(dev + held, cav, shared / "formulas")
    register(DEV, dev, HOSTS[:2])
    register(TEST, held, HOSTS)
    print("development", len(dev), "source-held", len(cold), "new queries", len(warm), flush=True)


def measure(stage, shared, binaries, workers):
    bind_allocation()
    host = os.uname().nodename
    lock = DIR / (stage + "_lock.json")
    for name, expected in json.loads(lock.read_text()).items():
        if digest(DIR / name) != expected:
            raise ValueError(f"changed registered manifest for {stage}")
    rows = [r for r in read_table(DIR / (stage + ".csv.gz")) if r["node"] == host]
    if not rows:
        raise ValueError(f"no {stage} runs on {host}")
    config = json.loads((STRICT / "commands.json").read_text())
    identity = digest(lock)
    measure_reference(rows, shared / "formulas", [str((binaries / s).resolve()) for s in SOLVERS],
                      Path("/tmp") / ("adaptive-smt-transfer-" + identity[:16]), workers,
                      DIR / stage / host, identity, config)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "measure"))
    p.add_argument("--stage", choices=(DEV, TEST, SESSIONS), default=DEV)
    p.add_argument("--cav", type=Path)
    p.add_argument("--shared", type=Path, required=True)
    p.add_argument("--binaries", type=Path)
    p.add_argument("--workers", type=int, default=120)
    args = p.parse_args()
    if args.action == "prepare":
        prepare_archive(args.cav, args.shared)
    else:
        measure(args.stage, args.shared, args.binaries, args.workers)
