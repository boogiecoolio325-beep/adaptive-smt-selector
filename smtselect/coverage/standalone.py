"""Auditable 1200 s three-binary reference runs with the single SMT engine per candidate."""

import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from queue import Queue
from time import perf_counter

import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from smtselect.data import digest
from smtselect.features import formula_input
from smtselect.fastest.local import physical_cpus
from smtselect.runner import run_stage
from smtselect.study.data import read_table, writer, put_json
from .features import ROOT
from .score import outcome
from .serve import decide
from .temporal import SIGNATURES

DIR = ROOT / "standalone"
OFFICIAL = ROOT / "official/temporal26"
SOLVERS = ("z3", "cvc5", "yices2")
OPTIONS = (
    ["tactic.default_tactic=(then simplify propagate-values solve-eqs elim-uncnstr simplify smt)"],
    [
        "-L",
        "smt2.6",
        "--no-incremental",
        "--no-type-checking",
        "--no-interactive",
        "--fp-exp",
        "--no-use-portfolio",
    ],
    ["--mcsat-l2o"],
)
LIMIT = 1200.0
MEMORY = 4 * 1024**3


def freeze(formulas, bins):
    bundle = joblib.load(OFFICIAL / "model.joblib")
    previous = read_table(OFFICIAL / "predictions.csv.gz")
    signatures = {r["instance"]: r["formula_sha256"] for r in read_table(SIGNATURES)}
    check = subprocess.run(
        [bins[1], "--lang=smt2", "--no-use-portfolio"],
        input=b"(set-logic QF_NIA)(get-option :use-portfolio)(exit)",
        capture_output=True,
        check=True,
    )
    if check.stdout.strip() != b"false":
        raise ValueError("cvc5 portfolio must be disabled")
    with writer(
        DIR / "predictions.csv.gz", ["instance", "formula_sha256", "solver", "preparation_s", "inference_s"]
    ) as out:
        for r in previous:
            k = r["instance"]
            p = formulas / k
            if hashlib.sha256(formula_input(p.read_bytes())[0]).hexdigest() != signatures[k]:
                raise ValueError("wrong original formula")
            pred, _ = decide(bundle, p)
            if pred["solver"] != r["solver"]:
                raise ValueError("deployed choice differs from historical frozen model")
            out.writerow(
                dict(
                    instance=k,
                    formula_sha256=signatures[k],
                    solver=SOLVERS[bundle["solvers"].index(pred["solver"])],
                    preparation_s=pred["feature_s"],
                    inference_s=pred["inference_s"],
                )
            )
    lock_commands(bins)
    print("frozen", len(previous), flush=True)


def lock_commands(bins):
    put_json(
        DIR / "commands.json",
        dict(
            solvers={
                s: dict(
                    sha256=digest(Path(b)),
                    options=arg,
                    version=subprocess.check_output([b, "--version"], text=True).splitlines()[0],
                )
                for s, b, arg in zip(SOLVERS, bins, OPTIONS)
            },
            max_wall_s=LIMIT,
            address_space_bytes=MEMORY,
            source_model_sha256=digest(OFFICIAL / "model.joblib"),
            cvc5_archive_sha256="ceb49bc7b2d6b0c221b7e1b1d201c9ae0c0ae10cf0cdd43f8700167c62b99ee1",
        ),
    )
    put_json(
        DIR / "freeze.json",
        {f: digest(DIR / f) for f in ("commands.json", "predictions.csv.gz", "PROTOCOL.md")},
    )


def verify():
    for f, h in json.loads((DIR / "freeze.json").read_text()).items():
        if digest(DIR / f) != h:
            raise ValueError("changed strict protocol: " + f)


def measure(formulas, bins, cache, workers):
    verify()
    rows = read_table(DIR / "predictions.csv.gz")
    info = json.loads((DIR / "commands.json").read_text())
    for s, b in zip(SOLVERS, bins):
        if digest(Path(b)) != info["solvers"][s]["sha256"]:
            raise ValueError("different executable: " + s)
    prlimit = shutil.which("prlimit")
    if not prlimit:
        raise ValueError("Linux prlimit executable required")
    for r in rows:
        if (
            hashlib.sha256(formula_input((formulas / r["instance"]).read_bytes())[0]).hexdigest()
            != r["formula_sha256"]
        ):
            raise ValueError("different reference input")
    cache.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(cache / (digest(DIR / "freeze.json")[:20] + ".sqlite3"))
    db.execute("PRAGMA journal_mode=WAL")
    db.execute(
        "CREATE TABLE IF NOT EXISTS trials(instance TEXT,solver TEXT,status TEXT,seconds REAL,cpu INTEGER,detail TEXT, PRIMARY KEY(instance,solver))"
    )
    done = set(db.execute("SELECT instance,solver FROM trials"))
    jobs = [(r["instance"], s) for r in rows for s in SOLVERS if (r["instance"], s) not in done]
    jobs.sort(key=lambda pair: hashlib.sha256("|".join(pair).encode()).digest())
    cpus = physical_cpus()[:workers]
    slots = Queue()
    for cpu in cpus:
        slots.put(cpu)
    state = threading.local()

    def init():
        state.cpu = slots.get()
        os.sched_setaffinity(0, {state.cpu})

    def one(job):
        k, s = job
        j = SOLVERS.index(s)
        options = info["solvers"][s]["options"]
        cmd = [prlimit, f"--as={MEMORY}", "--", bins[j], *options, str((formulas / k).resolve())]
        start = perf_counter()
        deadline = start + LIMIT
        status, detail = run_stage(cmd, deadline)
        dt = perf_counter() - start
        if status in ("sat", "unsat") and dt > LIMIT:
            status = "timeout"
        if status == "error" and any(
            v in detail.lower() for v in ("memory", "bad_alloc", "allocation", "malloc", "out of mem")
        ):
            status = "memout"
        return k, s, status, min(dt, LIMIT), state.cpu, detail

    with ThreadPoolExecutor(len(cpus), initializer=init) as pool:
        waiting = [pool.submit(one, t) for t in jobs]
        for i, f in enumerate(as_completed(waiting), 1):
            values = f.result()
            with db:
                db.execute("INSERT INTO trials VALUES (?,?,?,?,?,?)", values)
            if i % 100 == 0:
                print("reference", len(done) + i, "/", 3 * len(rows), flush=True)
    if db.execute("SELECT count(*) FROM trials").fetchone()[0] != len(rows) * 3:
        raise ValueError("reference set incomplete")
    fields = ("instance", "solver", "status", "seconds", "cpu", "detail")
    with writer(DIR / "reference.csv.gz", fields) as out:
        out.writerows(
            dict(zip(fields, r)) for r in db.execute("SELECT * FROM trials ORDER BY instance,solver")
        )
    put_json(
        DIR / "machine.json",
        dict(
            cpus=cpus,
            linux=os.uname().release,
            cpu_model=next(
                l.split(":", 1)[1].strip()
                for l in Path("/proc/cpuinfo").read_text().splitlines()
                if l.startswith("model name")
            ),
            trials=len(rows) * 3,
            limit_s=LIMIT,
            address_space_bytes=MEMORY,
        ),
    )
    db.close()
    print("reference complete", flush=True)


def score():
    verify()
    p = read_table(DIR / "predictions.csv.gz")
    trials = read_table(DIR / "reference.csv.gz")
    index = {(r["instance"], r["solver"]): r for r in trials}
    if len(index) != len(p) * 3 or len(index) != len(trials):
        raise ValueError("invalid reference population")
    t = np.full((len(p), 3), np.inf)
    for i, r in enumerate(p):
        fields = [index[r["instance"], s] for s in SOLVERS]
        answers = {v["status"] for v in fields if v["status"] in ("sat", "unsat")}
        if len(answers) > 1:
            raise ValueError("contradictory reference answers")
        for j, v in enumerate(fields):
            if v["status"] in ("sat", "unsat"):
                t[i, j] = float(v["seconds"])
    chosen = np.array([SOLVERS.index(r["solver"]) for r in p])
    ids = np.arange(len(p))
    overhead = np.array([float(r["preparation_s"]) + float(r["inference_s"]) for r in p])
    result = {}
    for limit in (60.0, 300.0, 1200.0):
        fixed = t <= limit
        union = fixed.any(axis=1)
        ok = t[ids, chosen] + overhead <= limit
        best = int(fixed.sum(axis=0).argmax())
        result[str(int(limit))] = dict(
            total=len(p),
            selector=outcome(ok, union),
            best_fixed=SOLVERS[best],
            fixed={s: outcome(fixed[:, j], union) for j, s in enumerate(SOLVERS)},
            gained_over_best_fixed=int((ok & ~fixed[:, best]).sum()),
            lost_to_best_fixed=int((~ok & fixed[:, best]).sum()),
        )
    put_json(DIR / "results.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("freeze", "measure", "score"))
    p.add_argument("--formulas", type=Path)
    p.add_argument("--bins", nargs=3)
    p.add_argument("--cache", type=Path)
    p.add_argument("--workers", type=int, default=96)
    a = p.parse_args()
    with threadpool_limits(1):
        if a.stage == "freeze":
            freeze(a.formulas, a.bins)
        elif a.stage == "measure":
            measure(a.formulas, a.bins, a.cache, a.workers)
        else:
            score()
