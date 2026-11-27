"""Learn relative success from directed formula graphs; emit one solver index per input."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy import sparse
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler, normalize
from xgboost import XGBRegressor

from .context_graph import WIDTH as GRAPH_WIDTH
from .motifs import WIDTH as OLD_WIDTH

METHODS = ("boost", "forest", "ridge", "mlp", "near8", "near48")
COMMITTEES = {"trees_near": ("boost", "forest", "near8"), "linear_near": ("ridge", "mlp", "near48")}


def members(method):
    return COMMITTEES.get(method, (method,))


def centered(a):
    return a - a.mean(axis=1, keepdims=True)


def logs(counts):
    a = counts.astype(np.float32, copy=True)
    np.log1p(a.data, out=a.data)
    return a


@lru_cache(maxsize=4)
def projection(width, destination):
    # An input-independent signed sketch preserves approximate angular similarity at query time.
    rng = np.random.default_rng(47231 + width)
    rows = np.repeat(np.arange(width), 3)
    cols = rng.integers(destination, size=len(rows))
    signs = rng.choice(np.array([-1, 1], np.float32), size=len(rows))
    return sparse.csr_matrix((signs, (rows, cols)), shape=(width, destination))


@dataclass
class Transform:
    idf: np.ndarray
    columns: np.ndarray
    numeric_scale: StandardScaler

    @classmethod
    def fit(cls, z, counts, y, weight):
        data = logs(counts)
        df = np.bincount(data.indices, minlength=GRAPH_WIDTH)
        idf = (1 + np.log((1 + len(z)) / (1 + df))).astype(np.float32)
        normalized = normalize(data.multiply(idf).tocsr(), copy=False)
        w = (weight / weight.sum()).astype(np.float32)
        targets = centered(y).astype(np.float32)
        targets -= np.average(targets, axis=0, weights=w)
        mean = normalized.T @ w
        variance = np.maximum(normalized.power(2).T @ w - mean**2, 0)
        covariance = normalized.T @ (targets * w[:, None])
        relevance = np.max(np.abs(covariance), axis=1) / np.sqrt(variance + 1e-6)
        relevance[df < 3] = -np.inf
        ordered = np.lexsort((np.arange(GRAPH_WIDTH), -relevance))
        chosen = ordered[np.isfinite(relevance[ordered])][:256]
        scaler = StandardScaler().fit(z[:, :-2 * OLD_WIDTH], sample_weight=weight)
        return cls(idf, chosen, scaler)

    def views(self, z, counts, need_dense, need_neighbors):
        data = logs(counts)
        weighted = normalize(data.multiply(self.idf).tocsr(), copy=False)
        dense = embedding = None
        if need_dense:
            dense = np.column_stack((z[:, :-OLD_WIDTH], data[:, self.columns].toarray(),
                                     weighted[:, self.columns].toarray())).astype(np.float32, copy=False)
        if need_neighbors:
            graph = (weighted @ projection(GRAPH_WIDTH, 192)).toarray()
            old = sparse.csr_matrix(z[:, -OLD_WIDTH:]) @ projection(OLD_WIDTH, 64)
            numeric = np.clip(self.numeric_scale.transform(z[:, :-2 * OLD_WIDTH]), -6, 6)
            embedding = np.column_stack((0.72 * normalize(graph), 0.42 * normalize(old.toarray()),
                                         0.48 * normalize(numeric))).astype(np.float32)
            embedding = normalize(embedding, copy=False)
        return dense, embedding


@dataclass
class Neighbors:
    embeddings: np.ndarray
    targets: np.ndarray
    weights: np.ndarray

    def scores(self, queries, ks):
        out = {k: np.zeros((len(queries), 3), np.float64) for k in ks}
        n = min(max(ks), len(self.targets))
        if not n:
            return out
        for start in range(0, len(queries), 128):
            block = queries[start:start + 128] @ self.embeddings.T
            # Stable tie breaking gives identical choices at batch and one-formula inference.
            similarity = np.rint(np.clip(block, -1, 1) * 32767).astype(np.int32)
            ids = np.argsort(-similarity, axis=1, kind="stable")[:, :n]
            near = np.take_along_axis(similarity, ids, axis=1) / 32767
            for k in ks:
                ix = ids[:, :k]
                weight = self.weights[ix] / (0.018 + np.maximum(0, 1 - near[:, :k]))**2
                term = np.sum(self.targets[ix] * weight[:, :, None], axis=1)
                out[k][start:start + len(block)] = term / np.maximum(1e-9, weight.sum(axis=1, keepdims=True))
        return out


@dataclass
class Head:
    features: Transform
    scale: object
    regressors: dict
    neighbors: object

    def predict(self, z, counts, methods):
        dense_methods = set(methods) - {"near8", "near48"}
        ks = [int(m[4:]) for m in methods if m.startswith("near")]
        x, embed = self.features.views(z, counts, bool(dense_methods), bool(ks))
        out = {}
        if ks:
            for k, value in self.neighbors.scores(embed, ks).items():
                out[f"near{k}"] = value
        scaled = np.clip(self.scale.transform(x), -6, 6) if dense_methods & {"ridge", "mlp"} else None
        for name in dense_methods:
            model = self.regressors[name]
            if name == "mlp":
                out[name] = centered(model.predict_proba(scaled))
            else:
                out[name] = centered(model.predict(scaled if name == "ridge" else x))
        return out


def fit_head(z, counts, y, weights, methods):
    informative = y.any(axis=1) & ~y.all(axis=1)
    weights = np.asarray(weights, float)
    # An all-success or all-failure row gives every action the same payoff.
    relative_weight = weights * np.where(informative, 1.0, 0.15)
    transform = Transform.fit(z, counts, y, relative_weight)
    dense_methods = set(methods) - {"near8", "near48"}
    use_neighbors = any(m.startswith("near") for m in methods)
    x, embed = transform.views(z, counts, bool(dense_methods), use_neighbors)
    target = centered(y.astype(np.float32))
    neighbor = None
    if use_neighbors:
        neighbor = Neighbors(embed[informative], target[informative], weights[informative])
    scale = scaled = None
    if dense_methods & {"ridge", "mlp"}:
        scale = StandardScaler().fit(x, sample_weight=relative_weight)
        scaled = np.clip(scale.transform(x), -6, 6)
    regressors = {}
    for name in sorted(dense_methods):
        if name == "boost":
            model = XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.065,
                                 max_bin=48, reg_lambda=5.0, colsample_bytree=0.5,
                                 random_state=2027, n_jobs=1)
        elif name == "forest":
            model = ExtraTreesRegressor(n_estimators=80, max_depth=18, min_samples_leaf=4,
                                        max_features=0.35, random_state=2027, n_jobs=1)
        elif name == "ridge":
            model = Ridge(alpha=90, solver="lsqr", tol=0.001)
        elif name == "mlp":
            model = MLPClassifier(hidden_layer_sizes=(80, 32), alpha=0.07, max_iter=90,
                                  batch_size=min(128, len(y)), random_state=2027)
        else:
            raise ValueError(name)
        regressors[name] = model.fit(scaled if name in ("ridge", "mlp") else x,
                                     y.astype(int) if name == "mlp" else target,
                                     sample_weight=relative_weight)
    return Head(transform, scale, regressors, neighbor)


def average(outputs, method):
    return np.mean([outputs[m] for m in members(method)], axis=0)


@dataclass
class Baseline:
    model: object
    anchor: int
    probability: bool
    bias: float = 0.0
    kind: str = "historical_model"

    def scores(self, z):
        values = np.asarray(self.model.scores(z))
        values = np.clip(values, 0, 1) if self.probability else values.copy()
        # Match the published baseline's tie break at the precision of its estimator.
        values[:, self.anchor] += self.bias + 1e-9
        return centered(values.astype(np.float64))

    def choose(self, z):
        return self.scores(z).argmax(axis=1)


@dataclass
class GraphPolicy:
    baseline: object
    anchor: int
    method: str
    full_weight: float
    graph_weight: float
    early: object = None
    full: object = None
    kind: str = "context_graph"

    def scores(self, z, counts):
        value = (1 - self.graph_weight) * self.baseline.scores(z)
        for blend, head in ((1 - self.full_weight, self.early), (self.full_weight, self.full)):
            if blend and head is not None:
                value += self.graph_weight * blend * average(head.predict(z, counts, members(self.method)), self.method)
        value[:, self.anchor] += 1e-9
        return value

    def choose(self, z, counts):
        return np.argmax(self.scores(z, counts), axis=1)
