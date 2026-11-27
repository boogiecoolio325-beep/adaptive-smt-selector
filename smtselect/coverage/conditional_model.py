"""Estimate membership in partially overlapping solver-success sets using training-only answer labels."""

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from xgboost import XGBClassifier

from .context_model import Transform, centered

FAMILIES = ("forest", "boost")
METHODS = ("flat", "joint", "conditional")
PAYOFF = ((np.arange(1, 7)[:, None] & [1, 2, 4]) != 0).astype(float)


@dataclass
class ClassProbabilities:
    classes: np.ndarray
    predictor: object

    @classmethod
    def fit(cls, family, x, y, w):
        classes, indices = np.unique(y, return_inverse=True)
        if not len(classes):
            raise ValueError("cannot fit a class distribution without observations")
        model = None
        if len(classes) > 1:
            if family == "forest":
                model = ExtraTreesClassifier(n_estimators=72, max_features=0.45, max_depth=17,
                                             min_samples_leaf=4, n_jobs=1, random_state=2971)
            elif family == "boost":
                model = XGBClassifier(n_estimators=80, max_depth=3, learning_rate=0.075, reg_lambda=4.0,
                                      colsample_bytree=0.55, max_bin=48, n_jobs=1, random_state=2971)
            else:
                raise ValueError(family)
            model.fit(x, indices, sample_weight=w)
        return cls(classes, model)

    def distribution(self, x, n):
        out = np.zeros((len(x), n), dtype=float)
        out[:, self.classes] = 1.0 if self.predictor is None else self.predictor.predict_proba(x)
        return out


@dataclass
class Collection:
    masked: object = None
    combined: object = None
    answer: object = None
    specialists: object = None

    @classmethod
    def fit(cls, family, methods, x, mask, truth, w):
        disagree = (mask > 0) & (mask < 7)
        available = mask > 0
        y = mask[disagree] - 1
        status = truth[disagree]
        part = x[disagree]
        weights = w[disagree]
        model = cls()
        if not len(y):
            return model
        if "flat" in methods or "conditional" in methods:
            model.masked = ClassProbabilities.fit(family, part, y, weights)
        if "joint" in methods:
            model.combined = ClassProbabilities.fit(family, part, 6 * status + y, weights)
        if "conditional" in methods:
            model.answer = ClassProbabilities.fit(
                family, x[available], truth[available], w[available] * np.where(disagree[available], 1.0, 0.25))
            model.specialists = []
            for code in range(2):
                active = status == code
                count = int(active.sum())
                specialist = ClassProbabilities.fit(family, part[active], y[active], weights[active]) if count else None
                model.specialists.append((specialist, count / (count + 50.0)))
        return model

    def scores(self, x, methods):
        if self.masked is None and self.combined is None:
            return {name: np.zeros((len(x), 3)) for name in methods}
        distributions = {}
        pooled = self.masked.distribution(x, 6) if {"flat", "conditional"}.intersection(methods) else None
        if "flat" in methods:
            distributions["flat"] = pooled
        if "joint" in methods:
            both = self.combined.distribution(x, 12).reshape(len(x), 2, 6)
            distributions["joint"] = both.sum(axis=1)
        if "conditional" in methods:
            probabilities = self.answer.distribution(x, 2)
            pred = np.zeros_like(pooled)
            for code, (model, shrink) in enumerate(self.specialists):
                d = pooled if model is None else (1 - shrink) * pooled + shrink * model.distribution(x, 6)
                pred += probabilities[:, code:code+1] * d
            distributions["conditional"] = pred
        return {name: centered(p @ PAYOFF) for name, p in distributions.items()}


@dataclass
class AnswerHead:
    transform: Transform
    models: dict

    @classmethod
    def fit(cls, z, graph, labels, truth, weights, requested):
        mask = labels @ np.array([1, 2, 4])
        if np.any((mask > 0) & ~np.isin(truth, [0, 1])):
            raise ValueError("a known successful formula needs a historical SAT or UNSAT answer")
        weights = np.asarray(weights, float)
        informative = (mask > 0) & (mask < 7)
        transform = Transform.fit(z, graph, labels, weights * np.where(informative, 1.0, 0.15))
        dense, _ = transform.views(z, graph, True, False)
        models = {}
        for family, methods in requested.items():
            models[family] = Collection.fit(family, methods, dense, mask, truth, weights)
        return cls(transform, models)

    def scores(self, z, graph, requested):
        dense, _ = self.transform.views(z, graph, True, False)
        return {(family, name): score for family, methods in requested.items()
                for name, score in self.models[family].scores(dense, methods).items()}


@dataclass
class AnswerPolicy:
    control: object
    early: AnswerHead
    full: AnswerHead
    family: str
    method: str
    weight: float
    kind: str = "status_conditional"

    def choose(self, z, graph):
        spec = {self.family: (self.method,)}
        key = self.family, self.method
        early = self.early.scores(z, graph, spec)[key]
        late = self.full.scores(z, graph, spec)[key]
        score = mix(self.control.scores(z, graph), early, late, self.weight, self.control.anchor)
        return score.argmax(axis=1)


def mix(control, early, full, weight, anchor):
    values = (1 - weight) * control + weight * (0.65 * early + 0.35 * full)
    values[:, anchor] += 1e-9
    return values
