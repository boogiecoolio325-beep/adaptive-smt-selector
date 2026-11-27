"""Select one solver from structural information before starting any solver process."""

from pathlib import Path
from time import perf_counter

import numpy as np

from smtselect.fastest.models import inputs
from smtselect.fastest.preprocess import FEATURE_COLUMNS, normalize, prepare
from .data import surface_design
from .features import surface


def decide(bundle, path):
    start = perf_counter()
    if "single" in bundle:
        from .single_features import features
        from .single_model import design

        rule = bundle["single"]
        if rule.kind == "fixed":
            if not Path(path).is_file():
                raise ValueError("input file not found")
            parsed = perf_counter()
            j = rule.anchor
        else:
            raw = Path(path).read_bytes()
            vector, counts, sha = features(raw)
            if bundle.get("incidence"):
                from . import incidence

                extra, second_sha = incidence.features(raw)
                if second_sha != sha:
                    raise ValueError("incidence graph used different formula data")
            if bundle.get("graph_context"):
                from scipy import sparse
                from . import context_graph

                graph, graph_sha = context_graph.extract(raw)
                if graph_sha != sha:
                    raise ValueError("context graph used different formula data")
            parsed = perf_counter()
            z = design(vector[None, :], counts[None, :])
            if bundle.get("incidence"):
                z = incidence.augment(z, extra[None, :])
            if bundle.get("graph_context"):
                j = int(rule.choose(z, sparse.csr_matrix(graph[None, :]))[0])
            else:
                j = int(rule.choose(z)[0])
        return dict(
            input=str(path),
            solver=bundle["solvers"][j],
            profile=bundle["source"],
            objective="solved_union_coverage",
            model=bundle["name"],
            solver_input="original",
            total_budget_s=bundle["limit_s"],
            feature_s=parsed - start,
            inference_s=perf_counter() - parsed,
        ), None
    if "robust" in bundle:
        from .rewrite import prepare as bounded

        rule = bundle["robust"]
        raw = Path(path).read_bytes()
        if rule.kind == "fixed":
            j = rule.anchor
            inference = 0.0
        else:
            _, z, _ = bounded(raw)
            t = perf_counter()
            j = int(rule.predict(z[None, :])[0])
            inference = perf_counter() - t
        data = normalize(raw) if bundle["normalized_solver_input"] else None
        return dict(
            input=str(path),
            solver=bundle["solvers"][j],
            objective="solved_union_coverage",
            profile=bundle["source"],
            model=bundle["name"],
            representation="base",
            solver_input="normalized" if data is not None else "original",
            total_budget_s=bundle["limit_s"],
            feature_s=perf_counter() - start - inference,
            inference_s=inference,
        ), data
    if "ordered" in bundle:
        from .scrambled import features, design
        from .official_model import transform

        rule = bundle["ordered"]
        if rule.model is None:
            if not Path(path).is_file():
                raise ValueError("input file not found")
            parsed = perf_counter()
            j = rule.anchor
        else:
            basic, counts, _ = features(Path(path).read_bytes())
            z = (
                design(basic[None, :], counts[None, :])
                if bundle["view"] == "position"
                else transform(basic[None, :])
            )
            parsed = perf_counter()
            j = int(rule.predict(z)[0])
        return dict(
            input=str(path),
            solver=bundle["solvers"][j],
            profile=bundle["source"],
            objective="solved_union_coverage",
            model=bundle["name"],
            solver_input="original",
            total_budget_s=bundle["limit_s"],
            feature_s=parsed - start,
            inference_s=perf_counter() - parsed,
        ), None
    if "neural" in bundle:
        from smtselect.features import FEATURES, extract_bytes
        from .motifs import extract as count
        from .rewrite import prepare as geometry
        from .multitask import encode

        router = bundle["neural"]
        if router.mode == "fixed":
            if not Path(path).is_file():
                raise ValueError("input file not found")
            parsed = perf_counter()
            j = router.anchor
        else:
            raw = Path(path).read_bytes()
            baseline, sha = extract_bytes(raw)
            _, theory, other = geometry(raw)
            histogram, last = count(raw)
            if not sha == other == last:
                raise ValueError("neural feature passes disagree on input")
            z = encode(np.array([[baseline[n] for n in FEATURES]]), theory[None, :], histogram[None, :])
            parsed = perf_counter()
            j = int(router.predict(z)[0])
        return dict(
            input=str(path),
            solver=bundle["solvers"][j],
            profile=bundle["source"],
            objective="solved_union_coverage",
            model=bundle["name"],
            solver_input="original",
            total_budget_s=bundle["limit_s"],
            feature_s=parsed - start,
            inference_s=perf_counter() - parsed,
        ), None
    if "algebra_rule" in bundle:
        from .algebra import prepare as eliminate

        rule = bundle["algebra_rule"]
        raw = Path(path).read_bytes()
        inference = 0.0
        if rule.kind == "fixed" and rule.anchor < 3:
            j = rule.anchor
            data = normalize(raw)
        else:
            data, features, _ = eliminate(raw)
            t = perf_counter()
            j = rule.anchor if rule.kind == "fixed" else int(rule.predict(features[None, :])[0])
            inference = perf_counter() - t
            if j < 3:
                data = normalize(raw)
        return dict(
            input=str(path),
            solver=bundle["solvers"][j % 3],
            objective="solved_union_coverage",
            profile="algebra",
            model=bundle["name"],
            representation="base" if j < 3 else "eliminated",
            solver_input="normalized",
            total_budget_s=bundle["limit_s"],
            feature_s=perf_counter() - start - inference,
            inference_s=inference,
        ), data
    if "motif_rule" in bundle:
        from smtselect.features import FEATURES, extract_bytes
        from .motifs import extract as count
        from .motif_model import design

        rule = bundle["motif_rule"]
        if rule.kind == "fixed":
            if not Path(path).is_file():
                raise ValueError("input file not found")
            parsed = perf_counter()
            j = rule.anchor
        else:
            raw = Path(path).read_bytes()
            features, sha = extract_bytes(raw)
            counts, motif_sha = count(raw)
            if sha != motif_sha:
                raise ValueError("formula feature passes disagree on input")
            z = design(np.array([[features[n] for n in FEATURES]]), counts[None, :])
            parsed = perf_counter()
            j = int(rule.predict(z)[0])
        return dict(
            input=str(path),
            solver=bundle["solvers"][j],
            objective="solved_union_coverage",
            profile=bundle["source"],
            model=bundle["name"],
            solver_input="original",
            total_budget_s=bundle["limit_s"],
            feature_s=parsed - start,
            inference_s=perf_counter() - parsed,
        ), None
    if "official" in bundle:
        from smtselect.features import FEATURES, extract
        from .official_model import transform

        rule = bundle["official"]
        if rule.model is None:
            if not Path(path).is_file():
                raise ValueError("input file not found")
            parsed = perf_counter()
            j = rule.anchor
        else:
            values, _ = extract(path)
            z = transform(np.array([[values[n] for n in FEATURES]]))
            if bundle.get("enriched", False):
                from .rewrite import prepare as richer
                from .rewrite_model import encode

                _, structure, _ = richer(Path(path).read_bytes())
                z = np.column_stack((z, encode(structure[None, :])))
            parsed = perf_counter()
            j = int(rule.predict(z)[0])
        return dict(
            input=str(path),
            solver=bundle["solvers"][j],
            objective="solved_union_coverage",
            profile=bundle["source"],
            model=rule.key,
            solver_input="original",
            total_budget_s=bundle["limit_s"],
            feature_s=parsed - start,
            inference_s=perf_counter() - parsed,
        ), None
    if bundle["source"] == "rewrite":
        from .rewrite import prepare as rewrite

        raw = Path(path).read_bytes()
        action = bundle["action"]
        if action.mode == "canonical_fixed":
            j = action.constant
            result = normalize(raw)
            infer = 0.0
        else:
            result, vector, _ = rewrite(raw)
            begin = perf_counter()
            j = int(action.predict(vector[None, :])[0])
            infer = perf_counter() - begin
            if j < 3:
                result = normalize(raw)
        return dict(
            input=str(path),
            solver=bundle["solvers"][j % 3],
            objective="solved_union_coverage",
            profile="rewrite",
            model=bundle["name"],
            representation="base" if j < 3 else "reduced",
            solver_input="normalized",
            total_budget_s=bundle["limit_s"],
            feature_s=perf_counter() - start - infer,
            inference_s=infer,
        ), result
    rule = bundle["rule"]
    view = rule.config.view
    canonical = None
    if view == "full":
        item = prepare(path)
        canonical = item.normalized
        z = inputs(np.array([[item.values[n] for n in FEATURE_COLUMNS]]), "normalized")
    elif view == "surface":
        raw = Path(path).read_bytes()
        z = surface_design(surface(raw)[0][None, :])
        if bundle["normalized_solver_input"]:
            canonical = normalize(raw)
    else:
        if not Path(path).is_file():
            raise ValueError("input file not found")
        if bundle["normalized_solver_input"]:
            canonical = normalize(Path(path).read_bytes())
    encoded = perf_counter()
    choice = rule.anchor if view == "fixed" else int(rule.predict(z)[0])
    return dict(
        input=str(path),
        solver=bundle["solvers"][choice],
        objective="solved_union_coverage",
        profile=bundle["source"],
        model=rule.config.key,
        solver_input="normalized" if bundle["normalized_solver_input"] else "original",
        total_budget_s=bundle["limit_s"],
        feature_s=encoded - start,
        inference_s=perf_counter() - encoded,
    ), canonical
