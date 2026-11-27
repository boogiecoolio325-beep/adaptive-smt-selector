"""Treat short runs as censored observations of the final deadline."""

from dataclasses import dataclass
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from .motifs import WIDTH
from .single_model import SinglePolicy


def targets(times, overhead):
    adjusted = times + overhead[:, None]
    early = (adjusted <= 300.0).astype(float)
    final = (adjusted <= 1200.0).astype(float)
    return early, final - early, final


PAIRS = ((0, 1), (0, 2), (1, 2))


@dataclass
class PairwiseHead:
    population: object
    directions: list

    def scores(self, z):
        x = z[:, :-WIDTH]
        prevalence = self.population.predict(x)
        result = np.tile(prevalence[:, [0]], (1, 3))
        for p, ((i, j), direction) in enumerate(zip(PAIRS, self.directions)):
            prob = direction if isinstance(direction, float) else direction.predict_proba(x)[:, 1]
            difference = prevalence[:, p + 1] * (2 * prob - 1) / 3.0
            result[:, i] += difference
            result[:, j] -= difference
        return result


def pairwise(z, y, w):
    x = z[:, :-WIDTH]
    different = np.column_stack([y[:, i] != y[:, j] for i, j in PAIRS])
    pop = ExtraTreesRegressor(
        n_estimators=56, max_features=0.4, min_samples_leaf=6, max_depth=16, n_jobs=1, random_state=2026
    )
    pop.fit(x, np.column_stack((y.mean(axis=1), different)), sample_weight=w)
    directions = []
    for k, (i, j) in enumerate(PAIRS):
        ix = different[:, k]
        better = y[ix, i] > y[ix, j]
        if len(set(better)) < 2:
            p = (w[ix][better].sum() + 1.0) / (w[ix].sum() + 2.0)
            directions.append(float(p))
        else:
            classifier = ExtraTreesClassifier(
                n_estimators=64,
                min_samples_leaf=4,
                max_depth=18,
                max_features=0.5,
                n_jobs=1,
                random_state=2026,
            )
            classifier.fit(x[ix], better.astype(int), sample_weight=w[ix])
            directions.append(classifier)
    return PairwiseHead(pop, directions)


@dataclass
class ClusterForest:
    gate: object
    global_model: object
    specialists: dict

    def scores(self, z):
        cluster = self.gate.head.predict(self.gate.embedding(z))
        values = self.global_model.scores(z)
        for c in np.unique(cluster):
            if int(c) in self.specialists:
                local, support = self.specialists[int(c)]
                rows = cluster == c
                strength = support / (support + 80.0)
                values[rows] += strength * (local.predict(z[rows, :-WIDTH]) - values[rows])
        return values


def head(kind, z, y, w, anchor):
    if kind == "pairwise":
        return pairwise(z, y, w)
    if kind == "cluster_forest":
        gate = head("cluster24", z, y, w, anchor)
        global_model = head("forest", z, y, w, anchor)
        clusters = gate.head.predict(gate.embedding(z))
        experts = {}
        for c in np.unique(clusters):
            ix = clusters == c
            if ix.sum() < 60:
                continue
            expert = ExtraTreesRegressor(
                n_estimators=32,
                min_samples_leaf=6,
                max_depth=10,
                max_features=0.5,
                n_jobs=1,
                random_state=2026,
            )
            expert.fit(z[ix, :-WIDTH], y[ix], sample_weight=w[ix])
            experts[int(c)] = (expert, int(ix.sum()))
        return ClusterForest(gate, global_model, experts)
    model = SinglePolicy(kind, anchor)
    if kind == "cluster24":
        model.scaler = StandardScaler().fit(z[:, : -2 * WIDTH], sample_weight=w)
        embed = model.embedding(z)
        k = min(24, len(z))
        model.head = MiniBatchKMeans(n_clusters=k, n_init=3, random_state=2026, batch_size=512)
        group = model.head.fit_predict(embed, sample_weight=w)
        count = np.bincount(group, weights=w, minlength=k)
        sums = np.column_stack([np.bincount(group, weights=w * col, minlength=k) for col in y.T])
        model.local = (sums + 10 * np.average(y, axis=0, weights=w)) / (count[:, None] + 10)
        return model
    x = z[:, :-WIDTH]
    if kind in ("forest", "extra"):
        cls = RandomForestRegressor if kind == "forest" else ExtraTreesRegressor
        model.head = cls(
            n_estimators=80, min_samples_leaf=6, max_depth=16, max_features=0.35, random_state=2026, n_jobs=1
        )
    elif kind == "tree":
        model.head = DecisionTreeRegressor(max_depth=6, min_samples_leaf=12, random_state=2026)
    elif kind == "boost":
        model.head = XGBRegressor(
            n_estimators=110,
            max_depth=4,
            learning_rate=0.065,
            reg_lambda=4.0,
            max_bin=48,
            colsample_bytree=0.5,
            random_state=2026,
            n_jobs=1,
        )
    elif kind == "mlp":
        model.scaler = StandardScaler().fit(x, sample_weight=w)
        x = np.clip(model.scaler.transform(x), -6, 6)
        model.head = MLPRegressor(
            hidden_layer_sizes=(64, 32), alpha=0.05, max_iter=150, early_stopping=True, random_state=2026
        )
    else:
        raise ValueError(kind)
    model.head.fit(x, y, sample_weight=w)
    return model


def probabilities(early, late, direct, mode):
    if mode == "direct":
        return direct
    if mode == "early":
        return early
    full = np.clip(early + late, 0.0, 1.0)
    return 0.5 * (direct + full) if mode == "combined" else full


@dataclass
class DeadlinePolicy:
    kind: str
    anchor: int
    mode: str
    bias: float
    early: object = None
    late: object = None
    direct: object = None

    def choose(self, z):
        if self.kind == "fixed":
            return np.full(len(z), self.anchor)
        values = [
            np.clip(h.scores(z), 0.0, 1.0) if h is not None else None
            for h in (self.early, self.late, self.direct)
        ]
        score = probabilities(*values, self.mode).copy()
        score[:, self.anchor] += self.bias + 1e-9
        return score.argmax(axis=1)
