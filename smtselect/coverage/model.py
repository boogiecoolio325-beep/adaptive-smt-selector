"""Predict conditional differences in the probability of obtaining an answer."""

from dataclasses import dataclass
from itertools import product

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor


@dataclass(frozen=True)
class Config:
    view: str
    method: str
    transfer: bool = False
    short: bool = False

    @property
    def key(self):
        return f"{self.view}/{self.method}/transfer{int(self.transfer)}/short{int(self.short)}"


def settings():
    yield Config("fixed", "constant")
    for view, method, transfer, short in product(
        ("surface", "full"), ("tree", "forest", "extra", "boost", "neighbors"), (False, True), (False, True)
    ):
        yield Config(view, method, transfer, short)


def best_constant(data, indices):
    solved = data.answered[indices] & (data.wall[indices] + data.costs["fixed"][indices, None] <= data.limit)
    return int(solved.sum(axis=0).argmax())


@dataclass
class CoverageRule:
    config: Config
    anchor: int
    predictor: object = None
    scaler: object = None
    bias: float = 0.0

    def values(self, z):
        if self.predictor is None:
            p = np.zeros((len(z), 3))
        else:
            p = self.predictor.predict(self.scaler.transform(z) if self.scaler is not None else z)
        p[:, self.anchor] += self.bias + 1e-10
        return p

    def predict(self, z):
        return self.values(z).argmax(axis=1)


def fit(config, main, target_rows, sources, allowed):
    anchor = best_constant(main, target_rows)
    rule = CoverageRule(config, anchor)
    if config.view == "fixed":
        return rule
    vectors = []
    targets = []
    weights = []
    for data, rows, scale in [
        (main, target_rows, 1.0),
        *(
            (s, np.array([i for i, g in enumerate(s.groups) if g in allowed], int), 0.25)
            for s in sources
            if config.transfer
        ),
    ]:
        if not len(rows):
            continue
        z = data.xs[config.view][rows]
        subsets = [(1.0, 1.0)]
        if config.short:
            subsets.extend(((0.10, 0.2), (0.33, 0.3)))
        for fraction, weight in subsets:
            solved = data.answered[rows] & (
                data.wall[rows] + data.costs[config.view][rows, None] <= data.limit * fraction
            )
            useful = solved.any(axis=1) & ~solved.all(axis=1)
            if not useful.any():
                continue
            vals = solved[useful].astype(float)
            # Centering by row preserves every pairwise utility difference. Rows where
            # all choices do equally well carry no information about which action helps.
            vectors.append(z[useful])
            targets.append(vals - vals.mean(axis=1, keepdims=True))
            weights.append(np.full(useful.sum(), weight * scale * len(target_rows) / len(rows)))
    if not vectors:
        return rule
    z, y, w = np.vstack(vectors), np.vstack(targets), np.concatenate(weights)
    if config.method == "tree":
        model = DecisionTreeRegressor(max_depth=4, min_samples_leaf=4, random_state=2025)
    elif config.method in ("forest", "extra"):
        cls = RandomForestRegressor if config.method == "forest" else ExtraTreesRegressor
        model = cls(
            n_estimators=48, max_depth=12, min_samples_leaf=3, max_features=0.8, n_jobs=1, random_state=2025
        )
    elif config.method == "boost":
        model = XGBRegressor(
            n_estimators=42, max_depth=3, learning_rate=0.09, min_child_weight=3, n_jobs=1, random_state=2025
        )
    else:
        rule.scaler = StandardScaler().fit(z)
        model = KNeighborsRegressor(
            n_neighbors=min(11, len(z)), weights="distance", algorithm="kd_tree", n_jobs=1
        )
        model.fit(rule.scaler.transform(z), y)
        rule.predictor = model
        return rule
    model.fit(z, y, sample_weight=w)
    rule.predictor = model
    return rule
