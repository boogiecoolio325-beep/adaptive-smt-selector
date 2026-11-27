"""Budget-aware cost, hurdle and regret estimators sharing the production CLI interface."""
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from smtselect.features import FEATURES
from .policy_tree import RegretTree

SEED = 2025
RATIOS = {
    "dag_nodes": ("and_nodes", "or_nodes", "not_nodes", "ite_nodes", "equalities", "inequalities",
                  "additions", "subtractions", "products", "div_mod_nodes", "nonlinear_products",
                  "power_nodes", "active_vars", "numerals", "dag_edges", "max_depth", "assertions"),
    "active_vars": ("cooccurring_var_pairs", "inequalities", "equalities", "bool_vars", "assertions"),
    "products": ("coefficient_factors",),
    "mean_var_uses": ("max_var_uses",),
}
IDX = {name: i for i, name in enumerate(FEATURES)}


def design(x):
    x = np.asarray(x)
    parts = [x]
    for den, nums in RATIOS.items():
        parts.append(x[:, [IDX[n] for n in nums]] / np.maximum(1., x[:, [IDX[den]]]))
    return np.column_stack(parts)


def family_weights(groups, power):
    _, inverse, size = np.unique(groups, return_inverse=True, return_counts=True)
    weights = size[inverse].astype(float) ** -power
    return weights / weights.mean()


@dataclass(frozen=True)
class Setting:
    method: str
    target: str
    leaf: int
    family_power: float

    @property
    def name(self):
        return f"{self.method}-{self.target}-leaf{self.leaf}-weight{self.family_power:g}"


LEGACY = Setting("tree", "legacy", 4, 0.)
CANDIDATES = [
    Setting(method, target, leaf, power)
    for method, target, leaves in [
        ("extra", "direct", (4, 16)), ("forest", "regret", (5, 20)),
        ("extra", "regret", (4, 16)), ("extra", "hurdle", (8, 24)),
        ("xgb", "regret", (6,)), ("xgb", "hurdle", (6,)),
        ("mlp", "direct", (0,)), ("mlp", "regret", (0,)),
        ("policy1", "regret", (8, 24)), ("policy3", "regret", (8, 24)),
    ]
    for leaf in leaves for power in (0., .5)
]


def estimator(conf):
    if conf.method in ("policy1", "policy3"):
        return RegretTree(int(conf.method[-1]), conf.leaf)
    if conf.method == "tree":
        return DecisionTreeRegressor(max_depth=8, min_samples_leaf=4, random_state=SEED)
    if conf.method == "xgb":
        return XGBRegressor(n_estimators=90, max_depth=3, min_child_weight=conf.leaf,
                            learning_rate=.06, reg_lambda=5., colsample_bytree=.85,
                            tree_method="hist", n_jobs=1, random_state=SEED)
    if conf.method == "mlp":
        return MLPRegressor(hidden_layer_sizes=(64, 32), alpha=.12, max_iter=260,
                            learning_rate_init=.001, tol=.0003, random_state=SEED)
    cls = RandomForestRegressor if conf.method == "forest" else ExtraTreesRegressor
    return cls(n_estimators=72, min_samples_leaf=conf.leaf, max_features=.8, max_depth=18,
               random_state=SEED, n_jobs=1)


@dataclass
class Model:
    setting: Setting
    limit: float
    predictor: object
    aux: object
    scaler: object
    prior: np.ndarray

    features = FEATURES

    @property
    def name(self):
        return self.setting.name

    def costs(self, x):
        kind = self.setting.target
        z = x if kind == "legacy" else design(x)
        if self.scaler is not None:
            z = self.scaler.transform(np.log1p(z))
        pred = np.clip(self.predictor.predict(z), 0., 1.)
        if kind == "hurdle":
            times = np.column_stack([h.predict(z) if h is not None else np.full(len(z), 0.5)
                                     for h in self.aux])
            pred = (1. - pred) + pred * np.clip(times, 0., .5)
        elif kind == "regret":
            # A common predicted oracle cost restores the units without changing the rank.
            oracle = np.clip(self.aux.predict(z), 0., 1. - pred.max(axis=1))
            pred = pred + oracle[:, None]
        elif kind == "legacy":
            pred = .75 * pred + .25 * self.prior
        return pred * (2 * self.limit)


@dataclass
class Blend:
    members: list

    features = FEATURES

    @property
    def name(self):
        return " + ".join(m.name for m in self.members)

    def costs(self, x):
        return np.mean([m.costs(x) for m in self.members], axis=0)


@dataclass
class Shrunk:
    base: Model
    fraction: float
    features = FEATURES

    @property
    def name(self):
        return f"{self.base.name}-prior{self.fraction:g}"

    def costs(self, x):
        return ((1 - self.fraction) * self.base.costs(x) +
                self.fraction * self.base.prior * (2 * self.base.limit))


def fit(conf, x, wall, answered, groups, limit):
    weights = family_weights(groups, conf.family_power)
    valid = answered & (wall <= limit)
    cost = np.where(valid, wall / (2 * limit), 1.)
    z = x if conf.target == "legacy" else design(x)
    scaler = aux = None
    if conf.method == "mlp":
        scaler = StandardScaler().fit(np.log1p(z), sample_weight=weights)
        z = scaler.transform(np.log1p(z))
    target = cost
    if conf.target == "regret":
        oracle = cost.min(axis=1)
        target = cost - oracle[:, None]
        aux = DecisionTreeRegressor(max_depth=5, min_samples_leaf=12, random_state=SEED)
        aux.fit(z, oracle, sample_weight=weights)
    elif conf.target == "hurdle":
        # A bounded ensemble regression on 0/1 estimates the success probability.
        target = valid.astype(float)
        aux = []
        for i in range(wall.shape[1]):
            solved = valid[:, i]
            h = estimator(conf) if solved.any() else None
            if h is not None:
                h.fit(z[solved], cost[solved, i], sample_weight=weights[solved])
            aux.append(h)
    predictor = estimator(conf)
    predictor.fit(z, target, sample_weight=weights)
    return Model(conf, limit, predictor, aux, scaler, np.average(cost, axis=0, weights=weights))
