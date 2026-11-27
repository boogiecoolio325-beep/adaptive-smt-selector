"""Estimate single-solver success after bounded products have been linearized."""

from dataclasses import dataclass
from itertools import product

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from .features import NAMES as SURFACE
from .rewrite import NAMES

ALL = (*SURFACE, *NAMES, "output_bytes")
IDX = {n: i for i, n in enumerate(ALL)}


def encode(z):
    exprs = np.maximum(1, z[:, IDX["dag_terms"] : IDX["dag_terms"] + 1])
    forms = np.maximum(1, z[:, IDX["forms"] : IDX["forms"] + 1])
    ratios = z[:, IDX["op_assert"] : len(SURFACE)] / forms
    return np.column_stack(
        (
            np.log1p(z),
            ratios,
            z[:, len(SURFACE) : -1] / exprs,
            z[:, IDX["linearized_products"]] / np.maximum(1, z[:, IDX["nonlinear_products"]]),
            z[:, IDX["small_int_vars"]] / np.maximum(1, z[:, IDX["int_vars"]]),
        )
    )


def arithmetic_prior(x):
    remaining = x[:, IDX["nonlinear_products"]] - x[:, IDX["linearized_products"]]
    # MCSat is an explicit candidate prior for residual nonlinear arithmetic.
    # The alternative is independently tested by grouped development validation.
    return np.where((remaining > 0) | (x[:, IDX["div_mod_terms"]] > 0), 2, 0)


def partitions(x):
    nv = x[:, IDX["int_vars"]]
    nonlinear = x[:, IDX["nonlinear_products"]]
    linearized = x[:, IDX["linearized_products"]]
    op_div = x[:, IDX["div_mod_terms"]] > 0
    algebra = np.where(
        op_div,
        4,
        np.where(nonlinear == 0, 0, np.where(linearized == nonlinear, 1, np.where(linearized > 0, 2, 3))),
    )
    dimension = np.digitize(nv, [3, 8, 24, 80])
    branching = np.digitize(x[:, IDX["disjunctions"]] + x[:, IDX["conditional_terms"]], [1, 5, 25])
    return [algebra, algebra * 5 + dimension, (algebra * 5 + dimension) * 4 + branching]


@dataclass(frozen=True)
class Setting:
    method: str
    augmentation: float = 0.0
    short: bool = False

    @property
    def key(self):
        return f"{self.method}/augment{self.augmentation:g}/short{int(self.short)}"


def settings():
    for m in ("fixed0", "fixed1", "fixed2", "arithmetic"):
        yield Setting(m)
    for m, aug, short in product(
        ("groups", "neighbors", "tree", "extra", "boost"), (0.0, 0.35, 1.0), (False, True)
    ):
        yield Setting(m, aug, short)


@dataclass
class Samples:
    x: np.ndarray
    times: np.ndarray
    overhead: np.ndarray
    groups: np.ndarray

    def subset(self, idx):
        return Samples(self.x[idx], self.times[idx], self.overhead[idx], self.groups[idx])


@dataclass
class Rule:
    setting: Setting
    anchor: int
    width: int
    head: object = None
    scaler: object = None
    targets: object = None
    empirical: object = None
    bias: float = 0.0
    fallback: str = "anchor"

    @classmethod
    def fit(cls, c, real, synthetic):
        success = real.times + real.overhead <= 5.0
        anchor = int(success.sum(axis=0).argmax())
        rule = cls(c, anchor, real.times.shape[1])
        if c.method.startswith("fixed") or c.method == "arithmetic":
            return rule
        xs = []
        ys = []
        ws = []
        for s, scale in ((real, 1.0), (synthetic, c.augmentation)):
            if not scale:
                continue
            for cap, weight in [(5.0, 1.0), (0.5, 0.20), (1.65, 0.3)] if c.short else [(5.0, 1.0)]:
                ok = s.times + s.overhead <= cap
                informative = ok.any(axis=1) & ~ok.all(axis=1)
                if not informative.any():
                    continue
                group = s.groups[informative]
                _, idx, num = np.unique(group, return_inverse=True, return_counts=True)
                # Limit the impact of hundreds of variants of one training family.
                w = num[idx].astype(float) ** -0.5
                vals = ok[informative].astype(float)
                xs.append(s.x[informative])
                ys.append(vals - vals.mean(axis=1, keepdims=True))
                ws.append(w / w.mean() * weight * scale * len(real.x) / len(s.x))
        if not xs:
            return rule
        x, y, w = np.vstack(xs), np.vstack(ys), np.concatenate(ws)
        if c.method == "groups":
            tables = []
            for part in partitions(x):
                records = {}
                for label in np.unique(part):
                    use = part == label
                    records[int(label)] = (np.sum(y[use] * w[use, None], axis=0), w[use].sum())
                tables.append(records)
            rule.head = tables
        elif c.method == "neighbors":
            z = encode(x)
            rule.scaler = StandardScaler().fit(z)
            rule.head = NearestNeighbors(n_neighbors=min(13, len(z)), algorithm="kd_tree").fit(
                rule.scaler.transform(z)
            )
            rule.targets = (y, w)
        else:
            if c.method == "tree":
                rule.head = DecisionTreeRegressor(max_depth=5, min_samples_leaf=6, random_state=2025)
            elif c.method == "extra":
                rule.head = ExtraTreesRegressor(
                    n_estimators=64,
                    max_depth=12,
                    min_samples_leaf=4,
                    max_features=0.8,
                    n_jobs=1,
                    random_state=2025,
                )
            else:
                rule.head = XGBRegressor(
                    n_estimators=64, max_depth=3, learning_rate=0.08, n_jobs=1, random_state=2025
                )
            rule.head.fit(encode(x), y, sample_weight=w)
        return rule

    def values(self, x):
        kind = self.setting.method
        if kind.startswith("fixed"):
            return np.eye(self.width)[np.full(len(x), int(kind[-1]))]
        if kind == "arithmetic":
            return np.eye(self.width)[self.default(x, "arithmetic")]
        if self.head is None:
            return np.zeros((len(x), self.width))
        if kind == "groups":
            values = np.zeros((len(x), self.width))
            for part, table in zip(partitions(x), self.head):
                for label in np.unique(part):
                    if int(label) in table:
                        hist, n = table[int(label)]
                        values[part == label] = (hist + 12 * values[part == label]) / (n + 12)
            return values
        if kind == "neighbors":
            dist, ix = self.head.kneighbors(self.scaler.transform(encode(x)))
            y, w = self.targets
            weight = w[ix] / (dist + 0.2)
            # Unfamiliar points have low total weight and revert smoothly to the prior.
            return (y[ix] * weight[:, :, None]).sum(axis=1) / (weight.sum(axis=1, keepdims=True) + 1.0)
        return self.head.predict(encode(x))

    def default(self, x, fallback):
        if fallback != "arithmetic":
            return np.full(len(x), self.anchor)
        j = arithmetic_prior(x)
        return np.where(j == 2, 2, 3) if self.width == 6 else j

    def predict(self, x):
        p = self.values(x)
        j = self.default(x, self.fallback)
        p[np.arange(len(x)), j] += self.bias + 1e-10
        return p.argmax(axis=1)


@dataclass
class Action:
    mode: str
    rule: Rule | None
    constant: int = -1

    def predict(self, x):
        if self.mode == "canonical_fixed":
            return np.full(len(x), self.constant)
        return self.rule.predict(x) + (3 if self.mode == "reduced" else 0)
