"""Single-action success models for original and equation-eliminated representations."""

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from .algebra_data import COLUMNS
from .features import NAMES as SURFACE
from .rewrite_data import COLUMNS as ORIGINAL
from .rewrite_model import encode, partitions

INDEX = {n: i for i, n in enumerate(COLUMNS)}


def design(z):
    reduced = z[:, len(ORIGINAL) :]
    before = z[:, : len(SURFACE)]
    return np.column_stack(
        (encode(z[:, : len(ORIGINAL)]), np.log1p(reduced), np.log1p(reduced) - np.log1p(before))
    ).astype(np.float32)


def strata(z):
    groups = partitions(z)
    reduction = z[:, INDEX["eliminated_forms"]] / np.maximum(1, z[:, INDEX["forms"]])
    shrink = np.digitize(reduction, [0.25, 0.75, 1.25])
    no_product = (z[:, INDEX["eliminated_op_*"]] == 0).astype(int)
    return [groups[0], groups[1], groups[1] * 4 + shrink, (groups[1] * 4 + shrink) * 2 + no_product]


@dataclass
class Model:
    kind: str
    anchor: int
    estimate: object = None
    bias: float = 0.0

    def scores(self, z):
        if self.kind == "fixed":
            return np.zeros((len(z), 6))
        if self.kind != "groups":
            return self.estimate.predict(design(z))
        out = np.zeros((len(z), 6))
        for labels, tables in zip(strata(z), self.estimate):
            for g in np.unique(labels):
                if g in tables:
                    count, n = tables[g]
                    out[labels == g] = (count + 10 * out[labels == g]) / (n + 10)
        return out

    def predict(self, z):
        s = self.scores(z)
        s[:, self.anchor] += self.bias + 1e-9
        return s.argmax(axis=1)


def fit(kind, z, wall, cost, families, original_union, anchor):
    model = Model(kind, anchor)
    if kind == "fixed":
        return model
    success = wall + cost <= 5.0
    mask = original_union & success.any(axis=1) & ~success.all(axis=1)
    if not mask.any():
        return Model("fixed", anchor)
    z, y, groups = z[mask], success[mask].astype(float), families[mask]
    y -= y.mean(axis=1, keepdims=True)
    _, idx, sizes = np.unique(groups, return_inverse=True, return_counts=True)
    w = sizes[idx].astype(float) ** -0.35
    w /= w.mean()
    if kind == "groups":
        model.estimate = []
        for labels in strata(z):
            table = {}
            for g in np.unique(labels):
                ix = labels == g
                table[int(g)] = ((y[ix] * w[ix, None]).sum(axis=0), w[ix].sum())
            model.estimate.append(table)
        return model
    if kind == "tree":
        model.estimate = DecisionTreeRegressor(max_depth=4, min_samples_leaf=7, random_state=2025)
    elif kind == "extra":
        model.estimate = ExtraTreesRegressor(
            n_estimators=80, max_depth=12, min_samples_leaf=4, max_features=0.7, n_jobs=1, random_state=2025
        )
    elif kind == "boost":
        model.estimate = XGBRegressor(
            n_estimators=80, max_depth=3, learning_rate=0.07, reg_lambda=3.0, n_jobs=1, random_state=2025
        )
    else:
        raise ValueError(kind)
    model.estimate.fit(design(z), y, sample_weight=w)
    return model
