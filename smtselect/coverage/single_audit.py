"""Compare structure-group preferences with the observed union without refitting a selector."""

import argparse
import hashlib
import json

import numpy as np

from smtselect.study.data import read_table, put_json
from .single_features import DIR, checked_counts
from .single_model import design
from .single_score import align
from .single_train import HISTORICAL_TESTS, matrix
from .standalone import SOLVERS, DIR as STRICT

DISPLAY = (
    "active_vars",
    "or_nodes",
    "ite_nodes",
    "max_poly_degree",
    "nonlinear_products",
    "geometry_finite_int_vars",
    "equalities",
    "inequalities",
    "shared_node_fraction",
    "max_log_abs_numeral",
)


def audit(profile):
    path = DIR / profile
    p = read_table(path / "predictions.csv.gz")
    historical = profile in HISTORICAL_TESTS
    source = "cav" if historical else "later"
    limit = 300 if historical else 1200
    table = read_table(DIR / (source + ".csv.gz"))
    ids = {r["instance"]: i for i, r in enumerate(table)}
    order = [ids[r["instance"]] for r in p]
    features = [table[i] for i in order]
    counts = checked_counts(source, table)[order]
    z = design(matrix(features), counts).astype("<f4", copy=False)
    if profile.startswith(("incidence_", "pair_gate_")):
        from . import incidence

        lookup = {(r["instance"], r["formula_sha256"]): r for r in read_table(DIR / "incidence.csv.gz")}
        extra = np.array(
            [[float(lookup[r["instance"], r["formula_sha256"]][c]) for c in incidence.NAMES] for r in p]
        )
        z = incidence.augment(z, extra).astype("<f4", copy=False)
    wall = align(p, read_table((path if historical else STRICT) / "reference.csv.gz"))
    success = wall <= limit
    union = success.any(axis=1)
    # Time, formula hashes, paths and source groups are never part of the estimator vector.
    equivalence = {}
    members = {}
    for i, (row, solved) in enumerate(zip(z, success)):
        k = hashlib.sha256(row.tobytes()).digest()
        if k not in equivalence:
            equivalence[k] = np.zeros(3, int)
        equivalence[k] += solved
        members.setdefault(k, []).append(i)
    upper = sum(int(s.max()) for s in equivalence.values())
    summary = dict(
        instances=len(p),
        union=int(union.sum()),
        different_feature_vectors=len(equivalence),
        same_features_best_possible_solved=upper,
        unavoidable_from_exact_feature_collisions=int(union.sum()) - upper,
    )
    summary["conflicting_identical_vectors"] = [
        {
            "feature_sha256": k.hex(),
            "all_solved": int(union[ix].sum()),
            "best_fixed": int(equivalence[k].max()),
            "cases": [
                {
                    "instance": p[i]["instance"],
                    "successful_candidates": [s for j, s in enumerate(SOLVERS) if success[i, j]],
                }
                for i in ix
            ],
        }
        for k, ix in members.items()
        if int(union[ix].sum()) > equivalence[k].max()
    ]
    if "cluster" in p[0]:
        prior = json.loads((path / "results.json").read_text())[str(limit)]
        labels = np.array([r["cluster"] for r in p])
        values = np.array([[float(r[col]) for col in DISPLAY] for r in features])
        groups = {}
        for label in sorted(set(labels), key=int):
            ix = labels == label
            quantiles = np.quantile(values[ix], [0.25, 0.5, 0.75], axis=0).T
            groups[label] = {
                **prior["clusters"][label],
                "features_quartiles": {col: q.tolist() for col, q in zip(DISPLAY, quantiles)},
            }
        supported = [g for g in groups.values() if g["training_support"]]
        summary.update(
            groups=groups,
            supported_clusters=len(supported),
            supported_clusters_with_best_training_favorite=sum(
                g["fixed"][SOLVERS.index(g["training_favorite"])] == max(g["fixed"]) for g in supported
            ),
        )
    put_json(path / "structure_audit.json", summary)
    print(profile, summary["different_feature_vectors"], int(union.sum()), upper, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", nargs="+", required=True)
    for dataset in p.parse_args().source:
        audit(dataset)
