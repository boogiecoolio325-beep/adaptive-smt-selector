"""Build novel single-query snapshots and measure the standalone solvers on pinned cores."""

import argparse
import hashlib
import json
import os
import random
import subprocess
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

from smtselect.data import digest
from smtselect.features import _COMMENTS, _DELIMITERS, _HEAD, _FORMULA, formula_input
from smtselect.study.data import ROOT as PREVIOUS, VALID, put_json, read_table, writer

ROOT = Path("studies/fastest")
REV = "0a11c0ffd3e235b638bccbc715acbc6db3404211"
REPO = "SMT-LIB/benchmark-submission"
PREFIX = "incremental/QF_NIA/20260619-elster/"
LOCAL = ("z3", "cvc5", "yices2")
LIMIT = 5.0


def development_keys():
    grouped = {}
    for r in read_table(PREVIOUS / "cav25/development.csv.gz"):
        grouped.setdefault(r["family"], []).append(r["instance"])
    return sorted(
        k
        for values in grouped.values()
        for k in sorted(values, key=lambda v: hashlib.sha256(v.encode()).digest())[:48]
    )


def commands(raw):
    """Yield complete top-level SMT-LIB commands, respecting strings and quoted symbols."""
    clean = _COMMENTS.sub(lambda m: b" " if m[0].startswith(b";") else m[0], raw)
    depth = 0
    for m in _DELIMITERS.finditer(clean):
        if m[0] == b"(":
            if depth == 0:
                start = m.start()
            depth += 1
        elif m[0] == b")":
            depth -= 1
            if depth < 0:
                raise ValueError("unbalanced commands")
            if depth == 0:
                command = clean[start : m.end()]
                yield _HEAD.match(command)[1], command
    if depth:
        raise ValueError("incomplete command")


def query_snapshots(raw, wanted):
    """Emit the registered query positions with exactly their active declarations and assertions."""
    scopes = [[]]
    logic = False
    position = 0
    for head, command in commands(raw):
        if head in _FORMULA:
            scopes[-1].append(command)
        elif head == b"set-logic":
            logic = command.split()[-1].rstrip(b")") == b"QF_NIA"
        elif head in (b"push", b"pop"):
            count = int(command.rstrip(b")").split()[-1])
            if count < 0 or (head == b"pop" and count >= len(scopes)):
                raise ValueError("invalid scope count")
            if head == b"push":
                scopes.extend([] for _ in range(count))
            elif count:
                del scopes[-count:]
        elif head == b"check-sat" and logic:
            position += 1
            if position in wanted:
                out = b"\n".join(
                    [b"(set-logic QF_NIA)", *(c for scope in scopes for c in scope), b"(check-sat)", b""]
                )
                formula_input(out)
                yield position, out
        elif head == b"exit":
            break
        elif head not in (b"set-info", b"get-info"):
            raise ValueError(f"unsupported snapshot command {head!r}")


def first_query(raw):
    """Replay SMT-LIB assertion scopes through the first ordinary check-sat."""
    for _, snapshot in query_snapshots(raw, {1}):
        return snapshot
    raise ValueError("no ordinary QF_NIA check-sat")


def get(url):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(
                urllib.request.Request(url, headers={"User-Agent": "adaptive-smt-selector"}), timeout=75
            ) as response:
                return response.read()
        except OSError:
            if attempt == 3:
                raise
            time.sleep(1 + attempt)


def fetch_snapshots(cache):
    tree = json.loads(get(f"https://api.github.com/repos/{REPO}/git/trees/{REV}?recursive=1"))
    if tree["truncated"]:
        raise ValueError("incomplete upstream tree")
    entries = [e for e in tree["tree"] if e["path"].startswith(PREFIX) and e["path"].endswith(".smt2")]

    def one(e):
        key = e["path"].removeprefix("incremental/QF_NIA/")
        path = cache / "raw" / key
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            raw = get(f"https://raw.githubusercontent.com/{REPO}/{REV}/{quote(e['path'])}")
            path.write_bytes(raw)
        raw = path.read_bytes()
        blob = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
        if blob != e["sha"]:
            raise ValueError(f"upstream blob mismatch: {key}")
        dst = cache / "snapshots" / key
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(first_query(raw))
        return dict(instance=key, git_blob=blob, snapshot_file_sha256=digest(dst))

    with ThreadPoolExecutor(12) as pool:
        manifest = sorted(pool.map(one, entries), key=lambda r: r["instance"])
    with writer(cache / "snapshots.csv.gz", list(manifest[0])) as out:
        out.writerows(manifest)
    print(f"Projected {len(manifest)} published input files", flush=True)


def physical_cpus():
    seen, cpus = set(), []
    for cpu in sorted(os.sched_getaffinity(0)):
        path = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        key = ((path / "physical_package_id").read_text().strip(), (path / "core_id").read_text().strip())
        if key not in seen:
            cpus.append(cpu)
            seen.add(key)
    return cpus


def measure(keys, root, dest, bins, workers):
    from queue import Queue

    cpus = physical_cpus()[:workers]
    slots = Queue()
    for cpu in cpus:
        slots.put(cpu)
    state = threading.local()

    def init():
        state.cpu = slots.get()
        os.sched_setaffinity(0, {state.cpu})

    commands = [[str(Path(p).resolve())] for p in bins]
    commands[2].append("--mcsat-l2o")
    for command in commands:
        if not os.access(command[0], os.X_OK):
            raise ValueError(f"executable missing: {command[0]}")
    machine = dict(
        limit_s=LIMIT,
        repeats=3,
        linux=os.uname().release,
        cpus=cpus,
        solver_sha256={s: digest(Path(c[0])) for s, c in zip(LOCAL, commands)},
        solver_versions={
            s: subprocess.check_output([c[0], "--version"], text=True).splitlines()[0]
            for s, c in zip(LOCAL, commands)
        },
        solver_options={s: c[1:] for s, c in zip(LOCAL, commands)},
    )

    def one(key):
        order = list(range(3))
        random.Random(hashlib.sha256(key.encode()).digest()).shuffle(order)
        out = []
        for repeat in range(3):
            for j in range(3):
                i = order[(j + repeat) % 3]
                start = time.perf_counter()
                try:
                    run = subprocess.run(
                        [*commands[i], str(root / key)],
                        stdin=subprocess.DEVNULL,
                        capture_output=True,
                        timeout=LIMIT,
                    )
                    elapsed = time.perf_counter() - start
                    tokens = [
                        line.strip()
                        for line in run.stdout.splitlines()
                        if line.strip() in (b"sat", b"unsat", b"unknown")
                    ]
                    if (
                        run.returncode in (0, 10, 20)
                        and len(tokens) == 1
                        and not any(line.lstrip().startswith(b"(error") for line in run.stdout.splitlines())
                    ):
                        result = tokens[0].decode() if elapsed <= LIMIT else "timeout"
                    else:
                        raise ValueError(
                            f"solver error {LOCAL[i]} on {key}: {(run.stderr or run.stdout)[:180]!r}"
                        )
                except subprocess.TimeoutExpired:
                    elapsed, result = LIMIT, "timeout"
                out.append(
                    dict(
                        instance=key,
                        solver=LOCAL[i],
                        repeat=repeat,
                        result=result,
                        seconds=min(elapsed, LIMIT),
                        cpu=state.cpu,
                    )
                )
        if {r["result"] for r in out} >= VALID:
            raise ValueError(f"contradictory results: {key}")
        return out

    dest.parent.mkdir(parents=True, exist_ok=True)
    temporary = dest.with_name(dest.stem + ".inprogress.gz")
    with (
        ThreadPoolExecutor(len(cpus), initializer=init) as pool,
        writer(temporary, ["instance", "solver", "repeat", "result", "seconds", "cpu"]) as w,
    ):
        for i, runs in enumerate(pool.map(one, keys), 1):
            w.writerows(runs)
            if i % 30 == 0:
                print(f"Measured {i}/{len(keys)}", flush=True)
    os.replace(temporary, dest)
    put_json(dest.with_name(dest.name.split(".")[0] + "_machine.json"), machine)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("fetch", "development", "test"))
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--bins", nargs=3, metavar=("Z3", "CVC5", "YICES"))
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()
    if args.stage == "fetch":
        fetch_snapshots(args.cache)
    else:
        if not args.bins:
            p.error("the three solver executables are required")
        local = ROOT / "local"
        if args.stage == "test" and not (ROOT / "freeze.json").exists():
            p.error("lock the test predictions before measurement")
        table = (
            args.cache / "local-dev.csv.gz"
            if args.stage == "development"
            else local / "test_features.csv.gz"
        )
        manifest = read_table(table)
        for r in manifest:
            if digest(args.cache / "normalized" / r["instance"]) != r["normalized_sha256"]:
                raise ValueError(f"wrong solver input bytes: {r['instance']}")
        keys = [r["instance"] for r in manifest]
        measure(
            keys, args.cache / "normalized", local / (args.stage + "_runs.csv.gz"), args.bins, args.workers
        )
