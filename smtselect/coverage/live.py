"""Exercise the production single-solver entry point under one real wall-clock deadline."""

import argparse
import json
import os
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import Queue
from pathlib import Path
from time import perf_counter

import joblib
from threadpoolctl import threadpool_limits

from smtselect.data import digest
from smtselect.fastest.local import LIMIT, LOCAL, physical_cpus
from smtselect.runner import execute
from smtselect.study.data import put_json, read_table, writer
from .rewrite import library
from .rewrite_data import DIR, check_lock
from .serve import decide


def init(cpu_queue, bins, directory):
    global bundle, commands, cpu, limits
    cpu = cpu_queue.get()
    os.sched_setaffinity(0, {cpu})
    limits = threadpool_limits(1)
    bundle = joblib.load(directory / "model.joblib")
    if bundle["source"] in ("algebra", "robust_local") or bundle["action"].mode != "canonical_fixed":
        library()
    commands = dict(zip(LOCAL, [[bins[0]], [bins[1]], [bins[2], "--mcsat-l2o"]]))


def one(task):
    path, row = task
    result = []
    for repeat in range(3):
        start = perf_counter()
        prediction, data = decide(bundle, path)
        solver = prediction["solver"]
        if solver != row["solver"] or prediction["representation"] != row["representation"]:
            raise ValueError("live and locked decisions differ")
        with tempfile.NamedTemporaryFile(suffix=".smt2") as f:
            f.write(data)
            f.flush()
            recorded = execute(
                [dict(solver=solver, max_wall_s="remaining")], commands, Path(f.name), start, LIMIT
            )
        attempts = recorded["attempts"]
        if len(attempts) > 1 or (attempts and attempts[0]["solver"] != solver):
            raise ValueError("one candidate per call")
        if attempts and attempts[0]["status"] == "error":
            raise ValueError("solver execution error: " + str(attempts[0]))
        result.append(
            dict(
                instance=row["instance"],
                repeat=repeat,
                solver=solver,
                representation=row["representation"],
                started=len(attempts),
                answer=recorded["answer"],
                status=attempts[0]["status"] if attempts else "preparation_timeout",
                elapsed_s=recorded["elapsed_s"],
                feature_s=prediction["feature_s"],
                inference_s=prediction["inference_s"],
                cpu=cpu,
            )
        )
    if len({r["answer"] for r in result if r["answer"] in ("sat", "unsat")}) > 1:
        raise ValueError("inconsistent live answers")
    return result


def run(formulas, bins, workers, cache, directory=DIR, verify=check_lock):
    verify()
    library()
    pred = read_table(directory / "predictions.csv.gz")
    cpus = physical_cpus()[:workers]
    q = Queue()
    for cpu_id in cpus:
        q.put(cpu_id)
    categories = [
        "instance",
        "repeat",
        "solver",
        "representation",
        "started",
        "answer",
        "status",
        "elapsed_s",
        "feature_s",
        "inference_s",
        "cpu",
    ]
    cache.mkdir(parents=True, exist_ok=True)
    allrows = []
    with ProcessPoolExecutor(len(cpus), initializer=init, initargs=(q, bins, directory)) as pool:
        for j in range(0, len(pred), 144):
            batch = pred[j : j + 144]
            save = cache / f"live-{j:04d}-{digest(directory / 'predictions.csv.gz')[:12]}.csv.gz"
            if not save.exists():
                tmp = save.with_suffix(".tmp.gz")
                with writer(tmp, categories) as out:
                    for result in pool.map(one, [(formulas / r["instance"], r) for r in batch]):
                        out.writerows(result)
                tmp.replace(save)
            allrows.extend(read_table(save))
            print("live", j + len(batch), "/", len(pred), flush=True)
    with writer(directory / "live_runs.csv.gz", categories) as out:
        out.writerows(allrows)
    put_json(
        directory / "live_machine.json",
        dict(
            cpus=cpus,
            limit_s=LIMIT,
            repeats=3,
            linux=os.uname().release,
            solver_sha256={s: digest(Path(b)) for s, b in zip(LOCAL, bins)},
            model_sha256=digest(directory / "model.joblib"),
        ),
    )


def score():
    check_lock()
    ref = read_table(DIR / "outcomes.csv.gz")
    runs = read_table(DIR / "live_runs.csv.gz")
    by_id = defaultdict(list)
    for r in runs:
        by_id[r["instance"]].append(r)
    if set(by_id) != {r["instance"] for r in ref}:
        raise ValueError("incomplete live population")
    answers = defaultdict(set)
    for rep in ("base", "reduced"):
        for trial in read_table(DIR / f"test_{rep}_runs.csv.gz"):
            if trial["result"] in ("sat", "unsat"):
                answers[trial["instance"]].add(trial["result"])
    counts = defaultdict(int)
    for row in ref:
        trials = by_id[row["instance"]]
        if sorted(int(t["repeat"]) for t in trials) != [0, 1, 2] or any(
            t["representation"] + "/" + t["solver"] != row["choice"] or int(t["started"]) not in (0, 1)
            for t in trials
        ):
            raise ValueError("live trial set differs from frozen decisions")
        for t in trials:
            if t["answer"] in ("sat", "unsat"):
                if (
                    t["answer"] != t["status"]
                    or int(t["started"]) != 1
                    or float(t["elapsed_s"]) > LIMIT + 1.0e-4
                ):
                    raise ValueError("accepted answer outside live budget")
                answers[row["instance"]].add(t["answer"])
        if len(answers[row["instance"]]) > 1:
            raise ValueError("live answer contradicts a reference answer")
        solved = sum(t["answer"] in ("sat", "unsat") for t in trials) >= 2
        counts["solved"] += solved
        for col in ("base_union", "reduced_union", "joint_union"):
            in_union = row[col] == "1"
            counts[col] += in_union
            counts["covered_" + col] += solved and in_union
        counts["live_only"] += solved and row["joint_union"] == "0"
        counts["solved_in_live_and_replay"] += solved and row["solved"] == "1"
    doc = dict(
        total=len(ref),
        calls=len(runs),
        attempt_count_frequency={str(j): sum(int(r["started"]) == j for r in runs) for j in (0, 1)},
        **counts,
    )
    put_json(DIR / "live_results.json", doc)
    print(json.dumps(doc), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("measure", "score"))
    p.add_argument("--profile", choices=("rewrite", "algebra", "robust_local"), default="rewrite")
    p.add_argument("--formulas", type=Path)
    p.add_argument("--bins", nargs=3)
    p.add_argument("--cache", type=Path)
    p.add_argument("--workers", type=int, default=40)
    a = p.parse_args()
    if a.profile == "robust_local":
        from .robust_data import DIR as robust_directory, check

        directory = robust_directory / a.profile
        if a.stage == "measure":
            run(a.formulas, a.bins, a.workers, a.cache, directory, lambda: check(directory))
        else:
            from .robust_score import score as robust_score

            robust_score(a.profile)
    elif a.profile == "algebra":
        from .algebra_data import DIR as algebra_directory, verify_freeze

        if a.stage == "measure":
            run(a.formulas, a.bins, a.workers, a.cache, algebra_directory, verify_freeze)
        else:
            from .algebra_score import score as algebra_score

            algebra_score()
    elif a.stage == "measure":
        run(a.formulas, a.bins, a.workers, a.cache)
    else:
        score()
