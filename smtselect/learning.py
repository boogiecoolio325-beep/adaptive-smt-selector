"""Cost regression and inference shared by training and the command-line selector."""

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from .data import LIMIT
from .features import FEATURES

MODELS = ("DecisionTree", "RandomForest", "XGBoost", "MLP")
SEED = 2025


def make_estimator(name):
    if name == "DecisionTree":
        return DecisionTreeRegressor(max_depth=8, min_samples_leaf=4, random_state=SEED)
    if name == "RandomForest":
        return RandomForestRegressor(n_estimators=96, max_depth=16, min_samples_leaf=3,
                                     max_features=0.85, random_state=SEED, n_jobs=4)
    if name == "XGBoost":
        return XGBRegressor(n_estimators=120, max_depth=4, learning_rate=0.06, subsample=0.9,
                            colsample_bytree=0.9, objective="reg:squarederror", tree_method="hist",
                            reg_lambda=4, random_state=SEED, n_jobs=4)
    if name == "MLP":
        return MLPRegressor(hidden_layer_sizes=(64, 32), alpha=0.01, max_iter=220, tol=0.0002,
                            learning_rate_init=0.001, random_state=SEED)
    raise ValueError(f"unknown model: {name}")


@dataclass
class CostModel:
    name: str
    features: tuple
    estimator: object
    scaler: StandardScaler | None
    prior: np.ndarray
    shrink: float

    def raw_costs(self, x):
        if self.scaler is not None:
            x = self.scaler.transform(np.log1p(x))
        return np.clip(self.estimator.predict(x), 0, 1) * (2 * LIMIT)

    def costs(self, x):
        return (1 - self.shrink) * self.raw_costs(x) + self.shrink * self.prior


def fit(name, x, cost, families, weight_power, shrink=0.0, features=FEATURES):
    _, groups, sizes = np.unique(families, return_inverse=True, return_counts=True)
    weights = sizes[groups].astype(float) ** -weight_power
    weights /= weights.mean()
    scaler = None
    if name == "MLP":
        scaler = StandardScaler().fit(np.log1p(x), sample_weight=weights)
        x = scaler.transform(np.log1p(x))
    estimator = make_estimator(name)
    estimator.fit(x, cost / (2 * LIMIT), sample_weight=weights)
    if name in ("RandomForest", "XGBoost"):
        estimator.set_params(n_jobs=1)
    return CostModel(name, tuple(features), estimator, scaler,
                     np.average(cost, weights=weights, axis=0), shrink)


def decision_rules(model, solvers):
    """Collapse identical solver decisions while preserving the fitted tree's argmin."""
    if not isinstance(model.estimator, DecisionTreeRegressor):
        raise ValueError("a single decision tree is required to export split rules")
    tree = model.estimator.tree_

    def visit(i):
        if tree.children_left[i] < 0:
            leaf = np.clip(tree.value[i, :, 0], 0, 1) * (2 * LIMIT)
            costs = (1 - model.shrink) * leaf + model.shrink * model.prior
            return solvers[int(costs.argmin())]
        left, right = visit(tree.children_left[i]), visit(tree.children_right[i])
        if left == right:
            return left
        return {"feature": model.features[tree.feature[i]], "threshold": float(tree.threshold[i]),
                "le": left, "gt": right}

    return {"input_precision": "IEEE-754 binary32", "tree": visit(0)}
