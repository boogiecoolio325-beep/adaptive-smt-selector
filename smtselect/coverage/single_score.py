"""Grade frozen choices against each independent three-engine reference intersection."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from smtselect.data import DATASET_2026, SOLVERS_2026, digest
from smtselect.study.data import read_table, put_json, writer
from .score import outcome
from .single_features import DIR, archive
from .single_train import HISTORICAL_TESTS, observed
from .standalone import DIR as LATER, OFFICIAL, SOLVERS


def reference(source, cache):
    path = DIR / source
    predictions = read_table(path / "predictions.csv.gz")
    keys = [r["instance"] for r in predictions]
    logs = archive(cache, set(keys))
    with writer(path / "reference.csv.gz", ["instance", "solver", "status", "seconds"]) as out:
        for k in keys:
            times, states = observed(logs, k)
            out.writerows(
                dict(instance=k, solver=s, status=a, seconds=t) for s, a, t in zip(SOLVERS, states, times)
            )


def align(predictions, runs, known=None):
    d = {(r["instance"], r["solver"]): r for r in runs}
    if (
        len(d) != len(runs)
        or len(d) != 3 * len(predictions)
        or len({r["instance"] for r in predictions}) != len(predictions)
    ):
        raise ValueError("Expected exactly three independent candidate records per formula")
    t = np.full((len(predictions), 3), np.inf)
    for i, row in enumerate(predictions):
        k = row["instance"]
        answers = set()
        for j, s in enumerate(SOLVERS):
            r = d[k, s]
            if r["status"] in ("sat", "unsat"):
                answers.add(r["status"])
                if known and known.get(k) and r["status"] != known[k]:
                    raise ValueError("reference answer disagrees with verified historical answer: " + k)
                dt = float(r["seconds"])
                if not np.isfinite(dt) or dt < 0:
                    raise ValueError("invalid successful runtime")
                t[i, j] = dt
        if len(answers) > 1:
            raise ValueError("contradictory single-engine answers: " + k)
    return t


def known_answers():
    consensus = {}
    for r in read_table(DATASET_2026):
        answers = {r[s + "_result"] for s in SOLVERS_2026} & {"sat", "unsat"}
        if len(answers) > 1:
            raise ValueError("disagreement in competition labels")
        if answers:
            consensus[r["instance"]] = answers.pop()
    return consensus


def grade(predictions, runs, cutoffs, official=False):
    t = align(predictions, runs, known_answers() if official else None)
    selected = np.array([SOLVERS.index(r["solver"]) for r in predictions])
    overhead = np.array([float(r["preparation_s"]) + float(r["inference_s"]) for r in predictions])
    rows = np.arange(len(t))
    o = {}
    all_outputs = []
    official_solved = (
        {r["instance"] for r in read_table(OFFICIAL / "predictions.csv.gz") if int(r["in_union"])}
        if official
        else set()
    )
    for limit in cutoffs:
        fixed = t <= limit
        union = fixed.any(axis=1)
        member = fixed[rows, selected]
        answered = t[rows, selected] + overhead <= limit
        best = int(fixed.sum(axis=0).argmax())
        detail = dict(
            total=len(t),
            prediction=outcome(member, union),
            selector=outcome(answered, union),
            outside_union=int((~union).sum()),
            membership_gained_over_best_fixed=int((member & ~fixed[:, best]).sum()),
            membership_lost_to_best_fixed=int((~member & fixed[:, best]).sum()),
            best_fixed=SOLVERS[best],
            fixed={s: outcome(fixed[:, i], union) for i, s in enumerate(SOLVERS)},
            gained_over_best_fixed=int((answered & ~fixed[:, best]).sum()),
            lost_to_best_fixed=int((~answered & fixed[:, best]).sum()),
            lost_to_overhead=int((fixed[rows, selected] & ~answered).sum()),
            expected_uniform_random_solved=float(fixed.sum() / 3),
            chosen=Counter(r["solver"] for r in predictions),
            unique_solutions={
                s: outcome(
                    answered & (fixed[:, i] & (fixed.sum(axis=1) == 1)),
                    fixed[:, i] & (fixed.sum(axis=1) == 1),
                )
                for i, s in enumerate(SOLVERS)
            },
        )
        successes = fixed.sum(axis=1)
        detail["where_choice_matters"] = {}
        for key, subset in (
            ("one_or_two", (successes == 1) | (successes == 2)),
            ("one", successes == 1),
            ("two", successes == 2),
        ):
            detail["where_choice_matters"][key] = {
                "eligible": int(subset.sum()),
                "correct_choice": int(member[subset].sum()),
                "fixed": {s: int(fixed[subset, j].sum()) for j, s in enumerate(SOLVERS)},
                "expected_uniform_random_hits": float(successes[subset].sum() / len(SOLVERS)),
            }
        set_id = fixed @ np.array([1, 2, 4], int)
        detail["by_solvable_set"] = {}
        for bits in range(8):
            members = [s for j, s in enumerate(SOLVERS) if bits & (1 << j)]
            subset = set_id == bits
            detail["by_solvable_set"]["|".join(members) or "none"] = dict(
                instances=int(subset.sum()),
                eligible=int(subset.sum()) if bits else 0,
                correct_choice=int(member[subset].sum()),
                wrong_choice=int((union & ~member & subset).sum()),
                solved_within_shared_budget=int(answered[subset].sum()),
                choices={s: int((subset & (selected == j)).sum()) for j, s in enumerate(SOLVERS)},
            )
        if official and limit == 1200.0:
            same = np.array([r["instance"] in official_solved for r in predictions])
            detail["historical_competition_union"] = {
                "size": int(same.sum()),
                "in_both_reference_unions": int((union & same).sum()),
                "only_strict": int((union & ~same).sum()),
                "only_archival": int((same & ~union).sum()),
                "correct_choices_in_historical_union": int((member & same).sum()),
                "correct_choices_outside_historical_union": int((member & ~same).sum()),
                "strict_selector_in_historical_union": int((answered & same).sum()),
            }
        if predictions and "cluster" in predictions[0]:
            cl = np.array([r["cluster"] for r in predictions])
            detail["clusters"] = {}
            for label in sorted(set(cl), key=int):
                mask = cl == label
                detail["clusters"][label] = dict(
                    samples=int(mask.sum()),
                    union=int(union[mask].sum()),
                    correct_choice=int(member[mask].sum()),
                    solved=int(answered[mask].sum()),
                    fixed=fixed[mask].sum(axis=0).tolist(),
                )
            detail["hindsight_one_solver_per_cluster_ceiling"] = sum(
                max(c["fixed"]) for c in detail["clusters"].values()
            )
        families = np.array([r["instance"].split("/")[0] for r in predictions])
        detail["families"] = {
            f: dict(
                total=int((families == f).sum()),
                prediction=outcome(member[families == f], union[families == f]),
                selector=outcome(answered[families == f], union[families == f]),
                fixed=fixed[families == f].sum(axis=0).tolist(),
            )
            for f in sorted(set(families))
        }
        o[str(int(limit))] = detail
        for i, r in enumerate(predictions):
            all_outputs.append(
                dict(
                    instance=r["instance"],
                    budget_s=int(limit),
                    solver=r["solver"],
                    correct_choice=int(member[i]),
                    prediction_eligible=int(union[i]),
                    solved=int(answered[i]),
                    in_union=int(union[i]),
                    overhead_s=overhead[i],
                    successful_candidates="|".join(s for j, s in enumerate(SOLVERS) if fixed[i, j]),
                )
            )
    return o, all_outputs


def score(source):
    if source in ("primary", "unseen_program"):
        from .deployment import deployed_profile

        source = deployed_profile(source)
    path = DIR / source
    for name, sha in json.loads((path / "freeze.json").read_text()).items():
        if digest(path / name) != sha:
            raise ValueError("changed after freezing: " + name)
    original = source in HISTORICAL_TESTS
    runs = read_table((path if original else LATER) / "reference.csv.gz")
    predictions = read_table(path / "predictions.csv.gz")
    res, rows = grade(
        predictions, runs, (300.0,) if original else (60.0, 300.0, 1200.0), official=not original
    )
    cluster_file = path / "cluster_training.json"
    if cluster_file.exists():
        learned = json.loads(cluster_file.read_text())
        for summary in res.values():
            groups = summary.get("clusters", {})
            votes = [np.array(v["successes"]) for v in learned.values()]
            anchor = int(np.sum(votes, axis=0).argmax())
            coverage = 0
            for g, result in groups.items():
                n = np.array(learned[g]["successes"]) if g in learned else np.zeros(3)
                j = anchor if n[anchor] == n.max() else int(n.argmax())
                result["training_support"] = learned.get(g, {}).get("count", 0)
                result["training_favorite"] = SOLVERS[j]
                coverage += result["fixed"][j]
            summary["training_cluster_favorite_solved_before_overhead"] = int(coverage)
    put_json(path / "results.json", res)
    with writer(path / "outcomes.csv.gz", list(rows[0])) as out:
        out.writerows(rows)
    print(source, {k: v["prediction"] for k, v in res.items()}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("reference", "score"))
    p.add_argument("--source", nargs="+", required=True)
    p.add_argument("--cache", type=Path)
    a = p.parse_args()
    for name in a.source:
        if a.stage == "reference":
            if name not in HISTORICAL_TESTS:
                p.error("local cross-year references are collected independently")
            reference(name, a.cache)
        else:
            score(name)
