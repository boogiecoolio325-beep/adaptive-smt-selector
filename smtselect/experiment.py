"""Lock a family-disjoint test set, select on development data, then score the holdout."""

import argparse
import csv
import gzip
import itertools
import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from .data import DATASET, LIMIT, SOLVERS, digest
from .features import FEATURES, GROUPS
from .learning import MODELS, SEED, fit
from .metrics import classification, observed_cost, performance, replay

WEIGHT_POWERS = (0.0, 0.5, 1.0)
SHRINKAGES = (0.0, 0.25, 0.5)
PROBES = [None, *itertools.product(range(len(SOLVERS)), (1, 5, 20, 60))]
MODEL_PATH = Path("artifacts/family_holdout.joblib")
RESULT_DIR = Path("results")


def save_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as dst:
        w = csv.DictWriter(dst, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


@dataclass
class Corpus:
    ids: np.ndarray
    groups: np.ndarray
    hashes: np.ndarray
    x: np.ndarray
    wall: np.ndarray
    answered: np.ndarray
    overhead: np.ndarray
    cost: np.ndarray


def load_data(path, solvers=SOLVERS):
    with gzip.open(path, "rt", newline="") as src:
        rows = list(csv.DictReader(src))
    ids = np.array([r["instance"] for r in rows])
    groups = np.array([r["family"] for r in rows])
    x = np.array([[float(r[k]) for k in FEATURES] for r in rows])
    overhead = np.array([float(r["feature_s"]) for r in rows])
    wall = np.array([[float(r[f"{s}_wall_s"]) for s in solvers] for r in rows])
    answered = np.array([[r[f"{s}_result"] in ("sat", "unsat") for s in solvers] for r in rows])
    if len(set(ids)) != len(ids) or not np.isfinite(x).all() or not np.isfinite(wall).all():
        raise ValueError("duplicate IDs or non-finite data")
    return Corpus(ids, groups, np.array([r["formula_sha256"] for r in rows]),
                  x, wall, answered, overhead, observed_cost(wall, answered))


def disjoint_training(train, evaluation, hashes):
    return train[~np.isin(hashes[train], hashes[evaluation])]


def split(data):
    names, counts = np.unique(data.groups, return_counts=True)
    sizes = dict(zip(names, counts))
    # Choose 1/3 of the families nearest 20% of instances; lexical order breaks ties.
    # This uses only family names and counts, before accessing solver outcomes.
    candidates = itertools.combinations(names, max(1, len(names) // 3))
    held = min(candidates, key=lambda g: abs(sum(sizes[s] for s in g) - 0.20 * len(data.ids)))
    mask = np.isin(data.groups, held)
    test = np.flatnonzero(mask)
    train = disjoint_training(np.flatnonzero(~mask), test, data.hashes)
    return train, test


def cv_score(values, groups):
    macro = np.mean([values[groups == g].mean() for g in np.unique(groups)])
    return float(macro), float(values.mean())


def tune(data, train, full_family_path=False):
    x, cost, groups = data.x[train], data.cost[train], data.groups[train]
    fold_groups = [v.rsplit("/", 1)[0] for v in data.ids[train]] if full_family_path else groups
    folds = list(GroupKFold(n_splits=4).split(x, groups=fold_groups))
    best = {}
    scores = []
    oof = {}
    for name in MODELS:
        for power in WEIGHT_POWERS:
            raw = np.empty_like(cost)
            prior = np.empty_like(cost)
            for a, b in folds:
                a = disjoint_training(a, b, data.hashes[train])
                model = fit(name, x[a], cost[a], groups[a], power)
                raw[b] = model.raw_costs(x[b])
                prior[b] = model.prior
            for shrink in SHRINKAGES:
                choices = ((1 - shrink) * raw + shrink * prior).argmin(axis=1)
                outcome = replay(data.wall[train], data.answered[train], choices, data.overhead[train])
                macro, pooled = cv_score(outcome.par2, groups)
                record = dict(model=name, weight_power=power, shrink=shrink, macro_family_par2_s=macro,
                              pooled_par2_s=pooled)
                scores.append(record)
                score = (pooled, macro) if full_family_path else (macro, pooled)
                if name not in best or score < best[name][0]:
                    best[name] = (score, record)
                    oof[name] = choices
        print(f"Validated {name}: {best[name][0]}", flush=True)
    winner = min(MODELS, key=lambda m: best[m][0])
    configs = {m: best[m][1] for m in MODELS}
    if full_family_path:
        return winner, configs, None, scores, []
    probe_scores = []
    for probe in PROBES:
        out = replay(data.wall[train], data.answered[train], oof[winner], data.overhead[train], probe)
        macro, pooled = cv_score(out.par2, groups)
        probe_scores.append((macro, pooled))
    probe = PROBES[min(range(len(PROBES)), key=lambda i: probe_scores[i])]
    return winner, configs, probe, scores, [
        dict(probe=None if p is None else SOLVERS[p[0]], seconds=None if p is None else p[1],
             macro_family_par2_s=m, pooled_par2_s=s) for p, (m, s) in zip(PROBES, probe_scores)]


def train_models(data, train, configs, features=FEATURES, names=MODELS):
    cols = [FEATURES.index(k) for k in features]
    models = {}
    for name in names:
        conf = configs[name]
        models[name] = fit(name, data.x[train][:, cols], data.cost[train], data.groups[train],
                           conf["weight_power"], conf["shrink"], features)
    return models


def timed_choices(model, x):
    rows = []
    elapsed = []
    for row in x:
        start = perf_counter()
        costs = model.costs(row[None, :])[0]
        rows.append(costs.argmin())
        elapsed.append(perf_counter() - start)
    return np.array(rows), np.array(elapsed)


def evaluate(data, train, test, configs, winner, models, probe, result_dir, *,
             training_data=None, solvers=SOLVERS):
    from .plots import draw
    if training_data is None:
        training_data = data
    wall, ans, cost = data.wall[test], data.answered[test], data.cost[test]
    x, feat_time = data.x[test], data.overhead[test]
    oracle = cost.argmin(axis=1)
    outcomes = {}
    kinds = {}
    confusions = {}
    classifications = []
    for i, solver in enumerate(solvers):
        outcomes[solver] = replay(wall, ans, np.full(len(test), i))
        kinds[solver] = "fixed"
    outcomes["VBS"] = replay(wall, ans, oracle)
    kinds["VBS"] = "oracle"
    for name, model in models.items():
        choices, pred_time = timed_choices(model, x)
        out = replay(wall, ans, choices, feat_time + pred_time)
        outcomes[name], kinds[name] = out, "single choice"
        scores = classification(cost, choices)
        confusions[name] = scores.pop("confusion")
        classifications.append(dict(model=name, **scores))
        if name == winner:
            picked, inference = choices, pred_time
    plan = replay(wall, ans, picked, feat_time + inference, probe)
    if probe is not None:
        outcomes["Probe+" + winner], kinds["Probe+" + winner] = plan, "sequential replay"
    metrics = [dict(policy=k, kind=kinds[k], **performance(v)) for k, v in outcomes.items()]
    save_csv(result_dir / "performance.csv", metrics)
    save_csv(result_dir / "classification.csv", classifications)
    save_json(result_dir / "confusion.json", {"order": solvers, "models": confusions})

    baseline = min(solvers, key=lambda s: outcomes[s].par2.mean())
    by_family = []
    for g in sorted(set(data.groups[test])):
        mask = data.groups[test] == g
        for name in [*solvers, winner, *(["Probe+" + winner] if probe else []), "VBS"]:
            run = outcomes[name]
            by_family.append(dict(family=g, policy=name, instances=int(mask.sum()),
                                  solved=int(run.solved[mask].sum()), mean_par2_s=float(run.par2[mask].mean())))
    save_csv(result_dir / "by_family.csv", by_family)
    preds = [dict(instance=data.ids[idx], choice=solvers[picked[i]], feature_s=feat_time[i],
                  inference_s=inference[i], solved=int(outcomes[winner].solved[i]),
                  elapsed_s=outcomes[winner].wall[i], par2_s=outcomes[winner].par2[i],
                  plan_solved=int(plan.solved[i]), plan_elapsed_s=plan.wall[i], plan_par2_s=plan.par2[i])
             for i, idx in enumerate(test)]
    save_csv(result_dir / "test_predictions.csv", preds)

    # Hold measured selection overhead constant to isolate the effect of feature values.
    rng = np.random.default_rng(SEED)
    importance = []
    for j, feature in enumerate(FEATURES):
        delta = []
        for _ in range(5):
            shuffled = x.copy()
            shuffled[:, j] = rng.permutation(x[:, j])
            pred = models[winner].costs(shuffled).argmin(axis=1)
            delta.append(replay(wall, ans, pred, feat_time + inference).par2.mean()
                         - outcomes[winner].par2.mean())
        importance.append(dict(feature=feature, delta_par2_s=float(np.mean(delta)),
                               repeat_sd_s=float(np.std(delta))))
    importance.sort(key=lambda r: -r["delta_par2_s"])
    save_csv(result_dir / "importance.csv", importance)
    ablations = [dict(removed="none", **performance(outcomes[winner]))]
    for group, removed in GROUPS.items():
        features = [k for k in FEATURES if k not in removed]
        reduced = train_models(training_data, train, configs, features, (winner,))[winner]
        reduced_x = x[:, [FEATURES.index(k) for k in features]]
        choices, elapsed = timed_choices(reduced, reduced_x)
        ablations.append(dict(removed=group, **performance(replay(wall, ans, choices, feat_time + elapsed))))
    save_csv(result_dir / "ablation.csv", ablations)
    draw(result_dir, outcomes, winner, probe, confusions, importance, ablations, solvers)
    return dict(best_fixed_test=baseline,
                selection_count={s: int((picked == i).sum()) for i, s in enumerate(solvers)},
                feature_mean_s=float(feat_time.mean()), inference_mean_s=float(inference.mean()),
                direct=performance(outcomes[winner]), fixed=performance(outcomes[baseline]),
                plan=performance(plan), virtual_best=performance(outcomes["VBS"]))


def run(path, model_path, result_dir):
    result_dir.mkdir(parents=True, exist_ok=True)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    data = load_data(path)
    train, test = split(data)
    winner, configs, probe, scores, probe_scores = tune(data, train)
    models = train_models(data, train, configs)
    # Freeze the deployable model and optional probe before evaluating the held-out families.
    joblib.dump(dict(format=1, solvers=SOLVERS, limit_s=LIMIT, model=models[winner], probe=probe),
                model_path, compress=3)
    save_csv(result_dir / "validation.csv", scores)
    save_csv(result_dir / "probe_validation.csv", probe_scores)
    manifest = dict(dataset_sha256=digest(path), model_sha256=digest(model_path), seed=SEED,
                    instances=len(data.ids), features=len(FEATURES), solvers=SOLVERS, limit_s=LIMIT,
                    development_families=sorted(set(data.groups[train])), development_n=len(train),
                    test_families=sorted(set(data.groups[test])), test_n=len(test),
                    excluded_development_duplicates=len(data.ids) - len(train) - len(test),
                    model=winner, configs=configs, probe=None if probe is None else [SOLVERS[probe[0]], probe[1]])
    save_json(result_dir / "protocol.json", manifest)
    print(f"Frozen model: {winner}; probe: {probe}", flush=True)
    summary = evaluate(data, train, test, configs, winner, models, probe, result_dir)
    save_json(result_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATASET)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--out", type=Path, default=RESULT_DIR)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.data, args.model, args.out)
