"""Train success margins from expression neighborhoods, giving each formula one vote."""

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from .official_model import transform
from .motifs import WIDTH


def design(raw, counts):
    counts = np.asarray(counts, np.float32).reshape(-1, 4, WIDTH // 4)
    frequencies = counts / np.maximum(1, counts.sum(axis=2, keepdims=True))
    return np.column_stack(
        (transform(raw), np.log1p(counts).reshape(len(raw), -1), np.sqrt(frequencies).reshape(len(raw), -1))
    ).astype(np.float32)


@dataclass
class MotifRule:
    kind: str
    anchor: int
    bias: float = 0.0
    estimator: object = None
    scaler: object = None
    neighbor: object = None
    margins: object = None
    weights: object = None

    def embedding(self, z):
        # Per-radius square-root frequencies give Hellinger distance within each block.
        numeric = z[:, : -2 * WIDTH]
        compact = 0.35 * np.clip(self.scaler.transform(numeric), -5, 5) / np.sqrt(numeric.shape[1])
        return np.column_stack((compact, z[:, -WIDTH:]))

    def scores(self, z):
        if self.kind == "fixed":
            return np.zeros((len(z), 3))
        if self.kind in ("neighbors", "blend"):
            dist, ix = self.neighbor.kneighbors(self.embedding(z))
            w = self.weights[ix] / np.maximum(0.02, dist) ** 2
            local = (self.margins[ix] * w[:, :, None]).sum(axis=1) / (1 + w.sum(axis=1, keepdims=True))
            if self.kind == "neighbors":
                return local
        numeric = z[:, :-WIDTH]
        if self.kind == "ridge":
            numeric = self.scaler.transform(numeric)
        global_scores = self.estimator.predict(numeric)
        return 0.5 * (global_scores + local) if self.kind == "blend" else global_scores

    def predict(self, z):
        s = self.scores(z)
        s[:, self.anchor] += self.bias + 1e-8
        return s.argmax(axis=1)


def fit(kind, z, target, groups, source_weights, anchor):
    rule = MotifRule(kind, anchor)
    if kind == "fixed":
        return rule
    target = target - target.mean(axis=1, keepdims=True)
    informative = np.ptp(target, axis=1) > 1e-6
    z, target, groups, source_weights = (v[informative] for v in (z, target, groups, source_weights))
    if not len(z):
        return MotifRule("fixed", anchor)
    _, index, size = np.unique(groups, return_inverse=True, return_counts=True)
    weights = source_weights * size[index].astype(float) ** -0.25
    weights = weights / weights.mean()
    if kind in ("neighbors", "blend"):
        rule.scaler = StandardScaler().fit(z[:, : -2 * WIDTH])
        rule.neighbor = NearestNeighbors(n_neighbors=min(21, len(z)), algorithm="brute", n_jobs=1).fit(
            rule.embedding(z)
        )
        rule.margins, rule.weights = target, weights
        if kind == "neighbors":
            return rule
    numeric = z[:, :-WIDTH]
    if kind == "ridge":
        rule.scaler = StandardScaler().fit(numeric)
        numeric = rule.scaler.transform(numeric)
        rule.estimator = Ridge(alpha=240.0, solver="cholesky")
    elif kind in ("extra", "blend", "forest"):
        estimator = RandomForestRegressor if kind == "forest" else ExtraTreesRegressor
        rule.estimator = estimator(
            n_estimators=72, min_samples_leaf=4, max_features=0.35, max_depth=18, n_jobs=1, random_state=2025
        )
    elif kind == "boost":
        rule.estimator = XGBRegressor(
            n_estimators=90,
            max_depth=4,
            colsample_bytree=0.5,
            reg_lambda=3.0,
            learning_rate=0.065,
            max_bin=64,
            n_jobs=1,
            random_state=2025,
        )
    else:
        raise ValueError(kind)
    rule.estimator.fit(numeric, target, sample_weight=weights)
    return rule
