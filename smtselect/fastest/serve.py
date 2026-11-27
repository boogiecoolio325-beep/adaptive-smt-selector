"""Production inference runs the exact same transform used to generate training features."""

from time import perf_counter
import numpy as np

from .preprocess import FEATURE_COLUMNS, prepare


def decide(bundle, path, role="cluster"):
    item = prepare(path)
    start = perf_counter()
    route = bundle["routes"][role]
    x = np.array([[item.values[k] for k in FEATURE_COLUMNS]], float)
    prob, groups = route.predict(x)
    ranked = np.argsort(-prob[0], kind="stable")
    names = bundle["solvers"]
    score_name = (
        "ranking_score" if route.config.method.startswith("paper_") else "estimated_probability_fastest"
    )
    result = dict(
        input=str(path),
        solver=names[ranked[0]],
        objective="fastest_top1",
        model=route.config.key,
        route=role,
        profile=bundle["profile"],
        ranking=[{"solver": names[j], score_name: round(float(prob[0, j]), 7)} for j in ranked],
        normalized_sha256=item.normalized_sha,
        solver_input="normalized" if bundle["normalized_solver_input"] else "original",
        total_budget_s=bundle["limit_s"],
        feature_s=round(item.elapsed, 7),
    )
    if groups is not None:
        k = int(groups[0])
        g = route.clusters
        result["cluster"] = dict(
            id=k,
            train_formulas=int(g.sizes[k]),
            train_unique_winners=dict(zip(names, g.counts[k].tolist())),
        )
        if hasattr(g, "paths"):
            result["cluster"]["conditions"] = g.paths[k]
    result["inference_s"] = round(perf_counter() - start, 7)
    return result, item.normalized
