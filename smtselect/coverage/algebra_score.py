"""Grade independent live single calls against the frozen three-candidate base union."""

import json
from collections import defaultdict

import numpy as np

from smtselect.fastest.local import LIMIT, LOCAL
from smtselect.study.data import put_json, read_table, writer
from .algebra_data import DIR, verify_freeze
from .algebra_train import source
from .score import outcome


def score():
    verify_freeze()
    features = read_table(DIR / "test_features.csv.gz")
    grade(DIR, features)


def grade(directory, features):
    predictions = read_table(directory / "predictions.csv.gz")
    trials = read_table(directory / "live_runs.csv.gz")
    names = [r["instance"] for r in predictions]
    if names != [r["instance"] for r in features]:
        raise ValueError("held population differs from the decision lock")
    by_id = defaultdict(list)
    answers = defaultdict(set)
    for r in read_table(directory / "test_base_runs.csv.gz"):
        if r["result"] in ("sat", "unsat"):
            answers[r["instance"]].add(r["result"])
    for r in trials:
        by_id[r["instance"]].append(r)
    if set(by_id) != set(names):
        raise ValueError("live trial population does not match predictions")
    live = []
    for row in predictions:
        k = row["instance"]
        series = by_id[k]
        if sorted(int(t["repeat"]) for t in series) != [0, 1, 2]:
            raise ValueError("expected three separate calls")
        for t in series:
            if (
                t["solver"] != row["solver"]
                or t["representation"] != row["representation"]
                or t["started"] not in ("0", "1")
            ):
                raise ValueError("unlocked solver or representation")
            if t["answer"] in ("sat", "unsat"):
                if (
                    float(t["elapsed_s"]) > LIMIT + 1.0e-4
                    or t["started"] != "1"
                    or t["answer"] != t["status"]
                ):
                    raise ValueError("invalid live success")
                answers[k].add(t["answer"])
        if len(answers[k]) > 1:
            raise ValueError("contradictory live and reference answers")
        live.append(sum(t["answer"] in ("sat", "unsat") for t in series) >= 2)
    live = np.array(live)
    t = source(directory / "test_base_runs.csv.gz", features)
    valid = t <= LIMIT
    union = valid.any(axis=1)
    fixed = t + np.array([float(r["base_preparation_s"]) for r in features])[:, None] <= LIMIT
    populations = np.array([r["population"] for r in features])
    family = np.array([r["family"] for r in features])

    def summarize(mask):
        matched = live & union & mask
        best = int(fixed[mask].sum(axis=0).argmax())
        return dict(
            total=int(mask.sum()),
            selector=outcome(matched, union & mask),
            fixed={n: outcome(fixed[:, j] & mask, union & mask) for j, n in enumerate(LOCAL)},
            best_fixed=LOCAL[best],
            fixed_solver_only={n: int(valid[mask, j].sum()) for j, n in enumerate(LOCAL)},
            gained_over_best_fixed=int((matched & ~fixed[:, best]).sum()),
            lost_to_best_fixed=int((~live & fixed[:, best] & mask).sum()),
            live_successes_outside_union=int((live & ~union & mask).sum()),
        )

    doc = dict(
        all=summarize(np.ones(len(names), bool)),
        populations={s: summarize(populations == s) for s in sorted(set(populations))},
        family={s: summarize(family == s) for s in sorted(set(family))},
        calls=len(trials),
        attempts={str(i): sum(int(t["started"]) == i for t in trials) for i in (0, 1)},
    )
    with writer(
        directory / "outcomes.csv.gz",
        [
            "instance",
            "population",
            "representation",
            "solver",
            "live_solved",
            "in_union",
            "solving_candidates",
        ],
    ) as out:
        for i, r in enumerate(predictions):
            out.writerow(
                dict(
                    instance=names[i],
                    population=populations[i],
                    representation=r["representation"],
                    solver=r["solver"],
                    live_solved=int(live[i]),
                    in_union=int(union[i]),
                    solving_candidates="|".join(s for j, s in enumerate(LOCAL) if valid[i, j]),
                )
            )
    put_json(directory / "results.json", doc)
    print(json.dumps(doc["all"]), flush=True)


if __name__ == "__main__":
    score()
