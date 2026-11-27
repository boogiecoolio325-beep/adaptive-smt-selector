"""Per-solver success margins for one single-engine action on each input."""

from dataclasses import dataclass

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.neighbors import NearestNeighbors
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from smtselect.features import FEATURES
from . import algebra_model, official_model
from .motifs import WIDTH


def design(x, counts):
    # Serialized training rows enter as float32. Round native rows at the same
    # point so log and ratio features fall on the same side of tree thresholds.
    x = np.asarray(x, dtype=np.float32)
    n = len(x)
    raw = official_model.transform(x[:, : len(FEATURES)])
    geometry = algebra_model.design(x[:, len(FEATURES) :])
    blocks = np.asarray(counts, dtype=np.float32).reshape(n, 4, WIDTH // 4)
    fractions = np.sqrt(blocks / np.maximum(1, blocks.sum(axis=2, keepdims=True)))
    return np.column_stack((raw, geometry, np.log1p(counts), fractions.reshape(n, WIDTH))).astype(np.float32)


@dataclass
class SinglePolicy:
    kind: str
    anchor: int
    head: object = None
    scaler: object = None
    local: object = None
    weights: object = None
    bias: float = 0.0

    def embedding(self, z):
        compact = np.clip(self.scaler.transform(z[:, : -2 * WIDTH]), -5, 5)
        return np.column_stack((compact * (0.5 / np.sqrt(compact.shape[1])), z[:, -WIDTH:]))

    def scores(self, z):
        if self.kind == "fixed":
            return np.zeros((len(z), 3))
        if self.kind.startswith("cluster"):
            return self.local[self.head.predict(self.embedding(z))]
        if self.kind == "neighbors":
            d, ix = self.head.kneighbors(self.embedding(z))
            w = self.weights[ix] / np.maximum(0.02, d) ** 2
            return (self.local[ix] * w[:, :, None]).sum(axis=1) / (1.0 + w.sum(axis=1, keepdims=True))
        x = z[:, :-WIDTH]
        if self.kind == "mlp":
            x = np.clip(self.scaler.transform(x), -6, 6)
        return self.head.predict(x)

    def choose(self, z):
        value = self.scores(z)
        value[:, self.anchor] += self.bias + 1e-9
        return value.argmax(axis=1)


def fit(kind, auxiliary, z, times, prep, groups):
    success = times + prep[:, None] <= 300
    anchor = int((times <= 300).sum(axis=0).argmax())
    policy = SinglePolicy(kind, anchor)
    if kind == "fixed":
        return policy
    y = success.astype(float)
    if auxiliary:
        y = (y + 0.22 * (times + prep[:, None] <= 60) + 0.1 * (times + prep[:, None] <= 10)) / 1.32
    y -= y.mean(axis=1, keepdims=True)
    keep = np.ptp(y, axis=1) > 1e-7
    if not keep.any():
        return SinglePolicy("fixed", anchor)
    _, inverse, sizes = np.unique(groups[keep], return_inverse=True, return_counts=True)
    w = sizes[inverse].astype(float) ** -0.2
    w /= w.mean()
    if kind.startswith("cluster") or kind == "neighbors":
        policy.scaler = StandardScaler().fit(z[:, : -2 * WIDTH])
        if kind == "neighbors":
            policy.head = NearestNeighbors(n_neighbors=min(21, keep.sum()), algorithm="brute", n_jobs=1)
            policy.head.fit(policy.embedding(z[keep]))
            policy.local, policy.weights = y[keep], w
            return policy
        k = min(int(kind.removeprefix("cluster")), len(z))
        policy.head = MiniBatchKMeans(n_clusters=k, n_init=3, random_state=2025, batch_size=512)
        strata = policy.head.fit_predict(policy.embedding(z))[keep]
        prior = np.average(y[keep], axis=0, weights=w)
        counts = np.bincount(strata, weights=w, minlength=k)
        sums = np.column_stack([np.bincount(strata, weights=col * w, minlength=k) for col in y[keep].T])
        policy.local = (sums + 12 * prior) / (counts[:, None] + 12)
        return policy
    x = z[keep, :-WIDTH]
    if kind == "tree":
        policy.head = DecisionTreeRegressor(max_depth=7, min_samples_leaf=10, random_state=2025)
    elif kind in ("extra", "forest"):
        cls = ExtraTreesRegressor if kind == "extra" else RandomForestRegressor
        policy.head = cls(
            n_estimators=96, max_depth=20, min_samples_leaf=4, max_features=0.45, n_jobs=1, random_state=2025
        )
    elif kind == "boost":
        policy.head = XGBRegressor(
            n_estimators=160,
            max_depth=4,
            learning_rate=0.055,
            reg_lambda=3.0,
            colsample_bytree=0.55,
            max_bin=64,
            n_jobs=1,
            random_state=2025,
        )
    elif kind == "mlp":
        policy.scaler = StandardScaler().fit(x)
        x = np.clip(policy.scaler.transform(x), -6, 6)
        policy.head = MLPRegressor(
            hidden_layer_sizes=(96, 32),
            early_stopping=len(x) >= 40,
            max_iter=180,
            alpha=0.025,
            random_state=2025,
        )
    else:
        raise ValueError(kind)
    policy.head.fit(x, y[keep], sample_weight=w)
    return policy
