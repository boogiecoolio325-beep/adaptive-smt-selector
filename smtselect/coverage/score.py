"""Count single-choice solved instances against the literal union of the three answer sets."""

import argparse
import json

import numpy as np

from smtselect.data import digest
from smtselect.study.data import put_json, read_table, writer
from .data import ROOT, SOURCES, test_outcomes


def outcome(solved, union):
    covered = int(solved.sum())
    n = int(union.sum())
    return dict(solved=covered, union=n, missing=n - covered, coverage=covered / n if n else None)


def score(source):
    d = ROOT / source
    lock = json.loads((d / "freeze.json").read_text())
    if any(digest(d / f) != sha for f, sha in lock.items()):
        raise ValueError("frozen choice file or model was modified")
    rows = read_table(d / "predictions.csv.gz")
    ids = [r["instance"] for r in rows]
    n = len(ids)
    cap, names = SOURCES[source]
    wall, answered = test_outcomes(source, ids)
    valid = answered & (wall <= cap)
    union = valid.any(axis=1)
    selected = np.array([int(r["index"]) for r in rows])
    if [names[i] for i in selected] != [r["solver"] for r in rows]:
        raise ValueError("solver indices disagree with saved names")
    prep = np.array([float(r["preparation_s"]) + float(r["inference_s"]) for r in rows])
    fixed_prep = np.array([float(r["fixed_preparation_s"]) for r in rows])
    idx = np.arange(n)
    actual = valid[idx, selected] & (wall[idx, selected] + prep <= cap)
    fixed = valid & (wall + fixed_prep[:, None] <= cap)
    best = int(fixed.sum(axis=0).argmax())
    exclusive = valid.sum(axis=1) == 1
    groups = np.array([s.split("/")[0] for s in ids])
    result = dict(
        total=n,
        solvers=names,
        budget_s=cap,
        selector=outcome(actual, union),
        solver_only_selector=outcome(valid[idx, selected], union),
        fixed={s: outcome(fixed[:, j], union) for j, s in enumerate(names)},
        best_fixed=names[best],
        gained_over_best_fixed=int((actual & ~fixed[:, best]).sum()),
        lost_to_best_fixed=int((~actual & fixed[:, best]).sum()),
        missing_due_to_overhead=int((valid[idx, selected] & ~actual).sum()),
        unique_solver={
            s: outcome(actual & exclusive & valid[:, j], exclusive & valid[:, j]) for j, s in enumerate(names)
        },
        family={
            g: dict(
                selector=outcome(actual[groups == g], union[groups == g]),
                fixed={s: outcome(fixed[groups == g, j], union[groups == g]) for j, s in enumerate(names)},
            )
            for g in np.unique(groups)
        },
        choice_counts={s: int((selected == j).sum()) for j, s in enumerate(names)},
    )
    fields = ["instance", "choice", "solved", "in_union", "overhead_s", "solving_candidates"]
    with writer(d / "outcomes.csv.gz", fields) as w:
        for i, k in enumerate(ids):
            w.writerow(
                dict(
                    instance=k,
                    choice=names[selected[i]],
                    solved=int(actual[i]),
                    in_union=int(union[i]),
                    overhead_s=prep[i],
                    solving_candidates="|".join(s for j, s in enumerate(names) if valid[i, j]),
                )
            )
    put_json(d / "results.json", result)
    print(source, result["selector"], names[best], result["fixed"][names[best]], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", nargs="+", choices=SOURCES, default=list(SOURCES))
    for s in p.parse_args().source:
        score(s)
