"""Measure matched historical training configurations independently of the later benchmark."""

import argparse
import hashlib
import json
import os
import shutil
from collections import defaultdict, deque
from itertools import cycle
from pathlib import Path

from smtselect.data import DATASET, DATASET_2026, SOLVERS as OLD_NAMES, digest
from smtselect.study.data import fingerprint, read_table, writer, put_json
from .features import ROOT
from .motifs import DIR as GRAPHS
from .standalone import DIR as STRICT, SOLVERS, measure_reference
from .temporal import SIGNATURES

DIR = ROOT / "matched"


def ordered_key(key, salt):
    return hashlib.sha256((salt + "|" + key).encode()).digest()


def balanced(rows, count, tag):
    buckets = defaultdict(list)
    for r in rows:
        buckets[r["family"], r["historical_mask"]].append(r)
    queues = [
        deque(sorted(buckets[k], key=lambda r: ordered_key(r["instance"], tag))) for k in sorted(buckets)
    ]
    chosen = []
    while queues and len(chosen) < count:
        for q in queues:
            chosen.append(q.popleft())
            if len(chosen) == count:
                break
        queues = [q for q in queues if q]
    return chosen


def prepare(originals, shared, bins):
    old = read_table(DATASET)
    held = {r["instance"] for r in read_table(STRICT / "predictions.csv.gz")}
    new = [r for r in read_table(DATASET_2026) if r["instance"] in held]
    sign = {r["instance"]: r for r in read_table(SIGNATURES)}
    graph = {r["instance"]: r for r in read_table(GRAPHS / "manifest.csv.gz")}

    def ids(r):
        k = r["instance"]
        if any(x[k]["formula_sha256"] != r["formula_sha256"] for x in (sign, graph)):
            raise ValueError("different source input")
        return (
            k,
            r["formula_sha256"],
            sign[k]["normalized_sha256"],
            fingerprint(r),
            graph[k]["motif_sha256"],
        )

    blocked = [set(c) for c in zip(*(ids(r) for r in new))]
    candidates = []
    for r in sorted(old, key=lambda v: v["instance"]):
        values = ids(r)
        if any(v in banned for v, banned in zip(values, blocked)):
            continue
        for v, banned in zip(values, blocked):
            banned.add(v)
        mask = "".join(
            "1" if r[s + "_result"] in ("sat", "unsat") and float(r[s + "_wall_s"]) <= 1200 else "0"
            for s in OLD_NAMES
        )
        candidates.append(
            dict(
                instance=r["instance"],
                formula_sha256=r["formula_sha256"],
                family=r["family"],
                historical_mask=mask,
            )
        )
    uniform = sorted(candidates, key=lambda r: ordered_key(r["instance"], "uniform"))[:2048]
    taken = {r["instance"] for r in uniform}
    diverse = balanced([r for r in candidates if r["instance"] not in taken], 2048, "diverse")
    rows = uniform + diverse
    long = {r["instance"] for r in balanced(rows, 768, "long")}
    assert len(rows) == 4096 and len(long) == 768
    # Each solver for a formula uses the same host, cap, memory, and executable release.
    assignments = {}
    for cap in (300, 1200):
        keys = sorted(
            (r["instance"] for r in rows if (r["instance"] in long) == (cap == 1200)),
            key=lambda k: ordered_key(k, "node"),
        )
        assignments.update(zip(keys, cycle(("node4", "node5"))))
    with writer(
        DIR / "training_inputs.csv.gz",
        ["instance", "formula_sha256", "family", "historical_mask", "budget_s", "node"],
    ) as out:
        for r in sorted(rows, key=lambda v: v["instance"]):
            k = r["instance"]
            out.writerow(dict(r, budget_s=1200 if k in long else 300, node=assignments[k]))
            target = shared / "formulas" / k
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(originals / k, target)
    info = json.loads((STRICT / "commands.json").read_text())
    (shared / "bin").mkdir(exist_ok=True)
    for name, b in zip(SOLVERS, bins):
        if digest(Path(b)) != info["solvers"][name]["sha256"]:
            raise ValueError("Wrong matched binary")
        shutil.copy2(b, shared / "bin" / name)
    put_json(DIR / "freeze.json", {p: digest(DIR / p) for p in ("training_inputs.csv.gz", "PROTOCOL.md")})
    print(len(candidates), "eligible", len(rows), "selected", len(long), "long", flush=True)


def measure(shared, workers):
    host = os.uname().nodename
    for p, sha in json.loads((DIR / "freeze.json").read_text()).items():
        if digest(DIR / p) != sha:
            raise ValueError("matched manifest changed")
    rows = [r for r in read_table(DIR / "training_inputs.csv.gz") if r["node"] == host]
    if host not in ("node4", "node5") or not rows:
        raise ValueError("matched host")
    cache = Path("/tmp") / ("chr-adaptive-smt-" + digest(DIR / "freeze.json")[:20])
    bins = [str(shared / "bin" / name) for name in SOLVERS]
    measure_reference(
        rows,
        shared / "formulas",
        bins,
        cache,
        workers,
        DIR / host,
        digest(DIR / "freeze.json"),
        json.loads((STRICT / "commands.json").read_text()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "measure"))
    p.add_argument("--shared", type=Path, required=True)
    p.add_argument("--formulas", type=Path)
    p.add_argument("--bins", nargs=3)
    p.add_argument("--workers", type=int, default=120)
    a = p.parse_args()
    if a.stage == "prepare":
        prepare(a.formulas, a.shared, a.bins)
    else:
        measure(a.shared, a.workers)
