"""Post-evaluation attribution control: hold the learned probes fixed and remove the feature-based fallback."""
import json
import numpy as np

from smtselect.data import digest
from .data import ROOT, SOURCES, put_json, read_table
from .replay import replay
from .score import performance
from .train import runtimes


def control(source, directory=ROOT):
    d = directory / source
    frozen = json.loads((d / "freeze.json").read_text())
    if any(digest(d / n) != sha for n, sha in frozen.items()):
        raise ValueError("a locked model, prediction or dataset has changed")
    validation = json.loads((d / "validation.json").read_text())
    results = json.loads((d / "results.json").read_text())
    labels_path = d / "test_labels.csv.gz"
    if digest(labels_path) != results["labels_sha256"]:
        raise ValueError("test label checksum mismatch")
    limit, names = SOURCES[source]
    main = names.index(validation["development_best_fixed"])
    prefix = [(s, cap) for s, cap in validation["adaptive_prefix"] if s != main]
    stages = [dict(solver=names[s], max_wall_s=cap) for s, cap in prefix]
    stages.append(dict(solver=names[main], max_wall_s="remaining"))
    put_json(d / "fixed_plan.json", dict(total_budget_s=limit, stages=stages))
    dev = read_table(d / "development.csv.gz")
    dev_out = replay(*runtimes(dev, names), main, 0., limit, prefix)
    rows = read_table(labels_path)
    outcomes = read_table(d / "outcomes.csv.gz")
    if [r["instance"] for r in rows] != [r["instance"] for r in outcomes]:
        raise ValueError("instance order differs")
    groups = np.array([r["instance"].split("/")[0] for r in rows])
    result = replay(*runtimes(rows, names), main, 0., limit, prefix)
    adaptive = np.array([int(r["adaptive_schedule_solved"]) for r in outcomes], bool)
    put_json(d / "matched_control.json", dict(
        timing="post-unblinding diagnostic using the frozen adaptive prefix and development-best fixed solver",
        fixed_main=names[main], adaptive_gains_over_control=int((adaptive & ~result[0]).sum()),
        adaptive_losses_to_control=int((~adaptive & result[0]).sum()),
        development=performance(dev_out, np.array([r["family"] for r in dev])),
        test=performance(result, groups),
        by_family={g: performance(tuple(a[groups == g] for a in result), groups[groups == g]) for g in np.unique(groups)}))


if __name__ == "__main__":
    for src in SOURCES:
        control(src)
