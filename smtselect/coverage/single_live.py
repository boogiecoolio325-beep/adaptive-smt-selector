"""Actually execute the frozen 1200-second choice once and intersect it with the reference union."""

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import shutil
import sqlite3
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from smtselect.data import digest
from smtselect.fastest.local import physical_cpus
from smtselect.metrics import Replay, performance
from smtselect.runner import execute
from smtselect.study.data import read_table, writer, put_json
from .score import outcome
from .serve import decide
from .single_features import DIR
from .single_score import align, known_answers
from .standalone import DIR as REF, SOLVERS, LIMIT, MEMORY, verify

FIELDS = (
    "instance",
    "solver",
    "cpu",
    "preparation_s",
    "inference_s",
    "launched",
    "status",
    "answer",
    "elapsed_s",
    "detail",
)


def init(cpus, path, bins):
    global cpu, bundle, commands, limits
    cpu = cpus.get()
    os.sched_setaffinity(0, {cpu})
    limits = threadpool_limits(1)
    bundle = joblib.load(path / "model.joblib")
    # Compiled, reusable extractors and model loading are process initialization.
    if bundle["single"].kind != "fixed":
        from .motifs import count_function
        from .rewrite import library

        library()
        count_function()
        if bundle.get("incidence"):
            from .incidence import function

            function()
        if bundle.get("graph_context"):
            from .context_graph import function

            function()
    reg = json.loads((REF / "commands.json").read_text())["solvers"]
    prlimit = shutil.which("prlimit")
    if not prlimit:
        raise ValueError("Linux prlimit required")
    commands = {s: [prlimit, f"--as={MEMORY}", "--", b, *reg[s]["options"]] for s, b in zip(SOLVERS, bins)}


def one(task):
    path, key, expected = task
    start = perf_counter()
    selection, data = decide(bundle, path)
    s = selection["solver"]
    if s != expected or data is not None:
        raise ValueError("online decision or representation differs from the frozen prediction")
    run = execute([dict(solver=s, max_wall_s="remaining")], commands, path, start, LIMIT)
    tries = run["attempts"]
    if len(tries) > 1 or (tries and tries[0]["solver"] != s):
        raise ValueError("more than one actual solver or a changed choice")
    return (
        key,
        s,
        cpu,
        selection["feature_s"],
        selection["inference_s"],
        len(tries),
        tries[0]["status"] if tries else "preparation_timeout",
        run["answer"],
        run["elapsed_s"],
        tries[0].get("detail", "") if tries else "",
    )


def measure(profile, formulas, bins, cache, workers):
    verify()
    path = DIR / profile
    preds = read_table(path / "predictions.csv.gz")
    old = {r["instance"]: r["formula_sha256"] for r in read_table(REF / "predictions.csv.gz")}
    if len(preds) != len(old) or {r["instance"]: r["formula_sha256"] for r in preds} != old:
        raise ValueError("held-out cohort changed")
    measure_cohort(path, preds, formulas, bins, cache, workers, path)


def measure_cohort(path, preds, formulas, bins, cache, workers, dest):
    for f, h in json.loads((path / "freeze.json").read_text()).items():
        if digest(path / f) != h:
            raise ValueError("changed model or prediction: " + f)
    reg = json.loads((REF / "commands.json").read_text())["solvers"]
    for s, b in zip(SOLVERS, bins):
        if digest(Path(b)) != reg[s]["sha256"]:
            raise ValueError("unexpected binary: " + s)
    if not preds or len({r["instance"] for r in preds}) != len(preds) or workers < 1:
        raise ValueError("a nonempty cohort of distinct formulas and at least one worker are required")
    dest.mkdir(parents=True, exist_ok=True)
    # No per-instance answer is read during this stage.
    from smtselect.features import formula_input

    for p in preds:
        k = p["instance"]
        if hashlib.sha256(formula_input((formulas / k).read_bytes())[0]).hexdigest() != p["formula_sha256"]:
            raise ValueError("wrong raw formula")
    cache.mkdir(parents=True, exist_ok=True)
    identity = hashlib.sha256(digest(path / "freeze.json").encode())
    for r in sorted(preds, key=lambda row: row["instance"]):
        identity.update(r["instance"].encode() + b"\0" + r["formula_sha256"].encode())
    cache_id = digest(path / "freeze.json")[:16] if dest == path else identity.hexdigest()[:24]
    db = sqlite3.connect(cache / (path.name + "-" + cache_id + ".sqlite3"))
    db.execute("PRAGMA journal_mode=WAL")
    db.execute(
        "CREATE TABLE IF NOT EXISTS live(instance TEXT PRIMARY KEY,solver TEXT,cpu INTEGER,preparation REAL,inference REAL,launched INTEGER,status TEXT,answer TEXT,elapsed REAL,detail TEXT)"
    )
    done = {r[0] for r in db.execute("SELECT instance FROM live")}
    jobs = [
        (formulas / r["instance"], r["instance"], r["solver"]) for r in preds if r["instance"] not in done
    ]
    jobs.sort(key=lambda v: hashlib.sha256(v[1].encode()).digest())
    alloc = physical_cpus()[:workers]
    pool = mp.get_context("fork")
    queue = pool.Queue()
    for i in alloc:
        queue.put(i)
    with ProcessPoolExecutor(
        len(alloc), mp_context=pool, initializer=init, initargs=(queue, path, bins)
    ) as ex:
        tasks = [ex.submit(one, j) for j in jobs]
        for i, f in enumerate(as_completed(tasks), 1):
            with db:
                db.execute("INSERT INTO live VALUES(?,?,?,?,?,?,?,?,?,?)", f.result())
            if i % 100 == 0:
                print("actual deployed decisions", i + len(done), "/", len(preds), flush=True)
    if db.execute("SELECT count(*) FROM live").fetchone()[0] != len(preds):
        raise ValueError("incomplete live run")
    with writer(dest / "live.csv.gz", FIELDS) as out:
        out.writerows(dict(zip(FIELDS, r)) for r in db.execute("SELECT * FROM live ORDER BY instance"))
    db.close()
    put_json(
        dest / "live_machine.json",
        dict(
            host=os.uname().nodename,
            cpus=alloc,
            limit_s=LIMIT,
            address_space_bytes=MEMORY,
            freeze_sha256=digest(path / "freeze.json"),
        ),
    )


def score(profile):
    path = DIR / profile
    live = read_table(path / "live.csv.gz")
    choice = {r["instance"]: r["solver"] for r in read_table(path / "predictions.csv.gz")}
    summary = grade_live(live, choice, read_table(REF / "reference.csv.gz"), known_answers())
    put_json(path / "live_results.json", summary)
    print(summary, flush=True)


def grade_live(live, choice, reference, known):
    if len(live) != len(choice) or {r["instance"]: r["solver"] for r in live} != choice:
        raise ValueError("different deployment choices")
    t = align(live, reference, known)
    truth = {r["instance"]: r["status"] for r in reference if r["status"] in ("sat", "unsat")}
    solved = []
    for r in live:
        if int(r["launched"]) not in (0, 1):
            raise ValueError("too many solver starts")
        valid = r["answer"] in ("sat", "unsat")
        if valid and (
            r["answer"] != known.get(r["instance"], r["answer"])
            or r["answer"] != truth.get(r["instance"], r["answer"])
        ):
            raise ValueError("wrong live answer")
        solved.append(valid and float(r["elapsed_s"]) <= LIMIT)
    solved = np.array(solved)
    fixed = t <= LIMIT
    union = fixed.any(axis=1)
    member = fixed[np.arange(len(live)), [SOLVERS.index(r["solver"]) for r in live]]
    best = int(fixed.sum(axis=0).argmax())
    measured_wall = {(r["instance"], r["solver"]): float(r["seconds"]) for r in reference}

    def timing(success, times):
        wall = np.minimum(times, LIMIT)
        return performance(Replay(success, wall, np.where(success, wall, 2 * LIMIT)))

    timings = {"selector": timing(solved, [float(r["elapsed_s"]) for r in live])}
    for j, solver in enumerate(SOLVERS):
        times = [measured_wall[r["instance"], solver] for r in live]
        timings[solver] = timing(fixed[:, j], times)
    summary = dict(
        total=len(live),
        budget_s=LIMIT,
        prediction=outcome(member, union),
        outside_union=int((~union).sum()),
        selector=outcome(solved & union, union),
        successes_outside_reference=int((solved & ~union).sum()),
        reference_hits_solved_again=int((member & solved).sum()),
        reference_hits_missing_in_live=int((member & ~solved).sum()),
        reference_misses_solved_in_live_union=int((union & ~member & solved).sum()),
        best_fixed=SOLVERS[best],
        fixed={s: outcome(fixed[:, j], union) for j, s in enumerate(SOLVERS)},
        rescued_over_best_fixed=int((solved & union & ~fixed[:, best]).sum()),
        lost_to_best_fixed=int((~solved & fixed[:, best]).sum()),
        launches=sum(int(r["launched"]) for r in live),
        timing_all_instances=timings,
    )
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("measure", "score"))
    p.add_argument("--source", default="primary")
    p.add_argument("--formulas", type=Path)
    p.add_argument("--bins", nargs=3)
    p.add_argument("--cache", type=Path)
    p.add_argument("--workers", type=int, default=96)
    args = p.parse_args()
    if args.source in ("primary", "unseen_program"):
        from .deployment import deployed_profile

        args.source = deployed_profile(args.source)
    if args.stage == "measure":
        measure(args.source, args.formulas, args.bins, args.cache, args.workers)
    else:
        score(args.source)
