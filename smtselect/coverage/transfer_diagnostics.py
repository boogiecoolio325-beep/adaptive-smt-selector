"""Find the largest possible single-choice hit count for identical observed input features."""

import argparse
import hashlib
from collections import defaultdict

import numpy as np

from smtselect.study.data import read_table, put_json
from .context_train import PRIMARY, SPECS
from .single_train import PROGRAM_FOLDS
from .standalone import SOLVERS
from .transfer_data import DIR, bind_allocation
from .transfer_inputs import Features
from .transfer_score import COHORTS, require_seal, CAV


def ceiling(keys, masks):
    counts = defaultdict(lambda: np.zeros(4, dtype=np.int64))
    for key, valid in zip(keys, masks, strict=True):
        counts[key] += (int(any(valid)), *valid)
    cells = np.stack(list(counts.values()))
    eligible = cells[:, 0]
    best = cells[:, 1:].max(axis=1)
    return dict(distinct_inputs=len(cells), cells_with_conflicting_choices=int((best < eligible).sum()),
                union=int(eligible.sum()), best_possible_hits=int(best.sum()),
                unavoidable_misses=int((eligible - best).sum()))


def keys(store, row):
    sha = row["formula_sha256"]
    z = store.z[store.idx[row["instance"], sha]]
    graph = store.graph.getrow(store.graph_index[sha])
    basic = hashlib.sha256(z.astype("<f4", copy=False).tobytes())
    old = basic.hexdigest()
    basic.update(graph.indices.astype("<i4", copy=False).tobytes())
    basic.update(graph.data.astype("<u4", copy=False).tobytes())
    return {"formula": sha, "anonymous_neighborhood": row["motif_sha256"], "numeric_and_motifs": old,
            "numeric_motifs_and_context": basic.hexdigest()}


def analyze(rows, features):
    masks = []
    tags = defaultdict(list)
    for r in rows:
        successful = r["successful_candidates"].split("|")
        masks.append([s in successful for s in SOLVERS])
        for kind, signature in features[r["instance"]].items():
            # Different outer folds have different fitted policies.
            tags[kind].append((r.get("profile", PRIMARY), signature))
    return {kind: ceiling(ids, masks) for kind, ids in tags.items()}


def run(group):
    primary = group == "primary"
    profiles = (PRIMARY,) if primary else CAV
    require_seal(group, profiles)
    store = Features(cross_year=primary)
    features = {}
    for profile in profiles:
        for r in read_table(DIR / profile / "predictions.csv.gz"):
            if r["instance"] not in features:
                features[r["instance"]] = keys(store, r)
    outcomes = read_table(DIR / (group + "_outcomes.csv.gz"))
    if primary:
        subsets = {name: [r for r in outcomes if r["cohort"] == name] for name in COHORTS}
        subsets["all_fresh"] = [r for r in outcomes if r["cohort"] != "published_2026"]
    else:
        subsets = {name: [r for r in outcomes if r["profile"] == name] for name in SPECS}
        subsets["combined"] = [r for r in outcomes if r["profile"] in PROGRAM_FOLDS]
    put_json(DIR / (group + "_feature_ceilings.json"), {s: analyze(rows, features) for s, rows in subsets.items()})


if __name__ == "__main__":
    bind_allocation()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group", choices=("primary", "cav"))
    run(p.parse_args().group)
