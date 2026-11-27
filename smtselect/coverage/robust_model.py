"""Minimize solver disagreement losses without allowing large benchmark families to dominate."""

from dataclasses import dataclass
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from .rewrite_model import encode, partitions


@dataclass
class RobustRule:
    kind: str
    anchor: int
    head: object = None
    bias: float = 0.0

    def scores(self, z):
        if self.kind == "fixed":
            return np.zeros((len(z), 3))
        if self.kind == "groups":
            result = np.zeros((len(z), 3))
            for part, table in zip(partitions(z), self.head):
                for group in np.unique(part):
                    if group in table:
                        y, total = table[group]
                        result[part == group] = (y + 8.0 * result[part == group]) / (total + 8.0)
            return result
        return self.head.predict(encode(z))

    def predict(self, z):
        result = self.scores(z)
        result[:, self.anchor] += self.bias + 1.0e-9
        return result.argmax(axis=1)


def quality(ok, union, groups):
    rates = []
    for group in np.unique(groups):
        members = groups == group
        if union[members].any():
            rates.append(ok[members].sum() / union[members].sum())
    rates.sort()
    if not rates:
        return (0.0, 0, 0.0)
    lower = np.mean(rates[: max(1, int(np.ceil(len(rates) / 4)))])
    average = float(np.mean(rates))
    return (float((lower + average) / 2), int(ok.sum()), average)


def fit(kind, power, dro, z, good, union, families):
    optimum = max(range(3), key=lambda j: quality(good[:, j] & union, union, families))
    model = RobustRule(kind, optimum)
    if kind == "fixed":
        return model
    mask = good.any(axis=1) & ~good.all(axis=1) & union
    if not mask.any():
        return RobustRule("fixed", optimum)
    groups, idx = np.unique(families, return_inverse=True)
    size = np.maximum(1, np.bincount(idx[union], minlength=len(groups)))
    y = good[mask].astype(float)
    y -= y.mean(axis=1, keepdims=True)
    weights = size.astype(float) ** (-power)
    for step in range(3 if dro else 1):
        w = weights[idx[mask]]
        w /= w.mean()
        if kind == "groups":
            tables = []
            for part in partitions(z[mask]):
                table = {}
                for g in np.unique(part):
                    ix = part == g
                    table[g] = ((y[ix] * w[ix, None]).sum(axis=0), w[ix].sum())
                tables.append(table)
            model.head = tables
        else:
            cls = RandomForestRegressor if kind == "forest" else ExtraTreesRegressor
            model.head = cls(
                n_estimators=56,
                min_samples_leaf=5,
                max_depth=14,
                max_features=0.75,
                n_jobs=1,
                random_state=2025,
            )
            model.head.fit(encode(z[mask]), y, sample_weight=w)
        if dro and step < 2:
            chosen = model.predict(z)
            misses = union & ~good[np.arange(len(z)), chosen]
            regret = np.bincount(idx[misses], minlength=len(groups)) / size
            weights *= np.exp(3.0 * regret)
    return model
