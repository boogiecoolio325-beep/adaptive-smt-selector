"""Compare the learned structural groups with each group's best possible constant choice."""

import json
from collections import defaultdict

import joblib
import numpy as np

from smtselect.fastest.local import LIMIT, LOCAL
from smtselect.study.data import read_table, put_json, writer
from .rewrite_data import DIR
from .rewrite_model import partitions
from .rewrite_train import features, reference


def name(group):
    algebra_size, branch = divmod(int(group), 4)
    algebra, size = divmod(algebra_size, 5)
    label = (
        "linear",
        "all_products_bounded",
        "some_products_bounded",
        "unbounded_products",
        "division_or_modulo",
    )[algebra]
    return label, ("0–2", "3–7", "8–23", "24–79", "80+")[size], ("0", "1–4", "5–24", "25+")[branch]


def trials_ceiling():
    runs = read_table(DIR / "test_base_runs.csv.gz")
    data = defaultdict(lambda: np.zeros((3, 3), dtype=bool))
    for r in runs:
        data[r["instance"]][int(r["repeat"]), LOCAL.index(r["solver"])] = (
            r["result"] in ("sat", "unsat") and float(r["seconds"]) <= LIMIT
        )
    repeat_union = sum(int(m.any(axis=1).sum()) for m in data.values())
    best_static = sum(int(m.sum(axis=0).max()) for m in data.values())
    return dict(
        repeat_union=repeat_union,
        static_choice_ceiling=best_static,
        difference=repeat_union - best_static,
        unstable_formulas=sum(bool(np.any(np.ptp(m.astype(int), axis=0))) for m in data.values()),
    )


def analyze():
    bundle = joblib.load(DIR / "model.joblib")
    sides = {}
    for stage in ("development", "test"):
        rows, z = features(stage)
        wall, overhead = reference(stage, rows)
        part = partitions(z)[-1]
        choice = bundle["action"].predict(z)
        sides[stage] = (part, wall, overhead, choice)
    chosen = read_table(DIR / "predictions.csv.gz")
    actual = json.loads((DIR / "results.json").read_text())
    output = []
    oracle = np.zeros(2, int)
    for g in np.unique(sides["test"][0]):
        label, size, branch = name(g)
        row = dict(algebra=label, integer_variables=size, or_and_ite_nodes=branch)
        for side, (part, wall, overhead, choice) in sides.items():
            ix = np.flatnonzero(part == g)
            if side == "development":
                row["development_count"] = len(ix)
                for j, s in enumerate(LOCAL):
                    row["development_base_" + s] = int(np.isfinite(wall[ix, j]).sum())
                continue
            actions = np.unique(choice[ix])
            if len(actions) != 1:
                raise ValueError("frozen model is not constant within the reported group")
            row["test_count"] = len(ix)
            row["chosen"] = chosen[ix[0]]["representation"] + "/" + chosen[ix[0]]["solver"]
            union = np.isfinite(wall[ix, :3]).any(axis=1)
            row["test_original_union"] = int(union.sum())
            for j, s in enumerate(LOCAL):
                row["test_base_" + s] = int(np.isfinite(wall[ix, j]).sum())
            row["covered_original"] = sum(
                bool(union[i])
                and wall[k, choice[k]] + float(chosen[k]["preparation_s"]) + float(chosen[k]["inference_s"])
                <= LIMIT
                for i, k in enumerate(ix)
            )
            # Optimistic grouping limit ignores preparation and even gives each group its test-optimal solver.
            oracle[0] += np.isfinite(wall[ix, :3]).sum(axis=0).max()
            oracle[1] += (np.isfinite(wall[ix]) & union[:, None]).sum(axis=0).max()
        output.append(row)
    with writer(DIR / "clusters.csv.gz", list(output[0])) as f:
        f.writerows(output)
    doc = dict(
        groups=len(output),
        groups_without_training_examples=sum(r["development_count"] == 0 for r in output),
        original_union=actual["original_union"]["union"],
        original_coverage=actual["original_union"]["solved"],
        group_oracle_base=int(oracle[0]),
        group_oracle_both_representations=int(oracle[1]),
        repeats=trials_ceiling(),
    )
    if sum(r["covered_original"] for r in output) != doc["original_coverage"]:
        raise ValueError("group totals disagree with evaluation")
    put_json(DIR / "group_limits.json", doc)
    print(json.dumps(doc), flush=True)


if __name__ == "__main__":
    analyze()
