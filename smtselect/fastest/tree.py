"""Supervised partitions with readable formula thresholds and within-leaf winner counts."""

from dataclasses import dataclass
from itertools import product
from typing import ClassVar

import numpy as np
from sklearn.tree import DecisionTreeClassifier

from smtselect.features import FEATURES
from smtselect.study.models import RATIOS, family_weights
from .models import inputs


@dataclass(frozen=True)
class TreeConfig:
    view: str
    depth: int
    min_leaf: int
    family_power: float
    method: ClassVar[str] = "supervised_tree"

    @property
    def key(self):
        return f"{self.view}/tree/depth{self.depth}/leaf{self.min_leaf}/family{self.family_power:g}"


def settings():
    return [
        TreeConfig("normalized", depth, leaf, weight)
        for depth, leaf, weight in product((2, 4, 6), (12, 32), (0.0, 0.5))
    ]


def column_names(view):
    names = [*FEATURES, *(f"{num}/{den}" for den, nums in RATIOS.items() for num in nums)]
    names = [f"log1p(raw.{n})" for n in names] + (
        [f"log1p(normalized.{n})" for n in names]
        + [f"log1p(normalized.{n})-log1p(raw.{n})" for n in FEATURES]
        if view == "normalized"
        else []
    )
    return names


@dataclass
class TreeGroups:
    view: str
    tree: DecisionTreeClassifier
    leaves: np.ndarray
    sizes: np.ndarray
    counts: np.ndarray
    weighted_counts: np.ndarray
    prior: np.ndarray
    paths: list

    def assign(self, x):
        return np.searchsorted(self.leaves, self.tree.apply(inputs(x, self.view)))

    def probabilities(self, group):
        hist = self.weighted_counts[group]
        return (hist + 8.0 * self.prior) / (hist.sum(axis=1, keepdims=True) + 8.0)


@dataclass
class TreeRoute:
    config: TreeConfig
    clusters: TreeGroups

    @classmethod
    def fit(cls, conf, x, y, families):
        labeled = y >= 0
        z = inputs(x, conf.view)
        names = column_names(conf.view)
        if len(names) != z.shape[1] or not labeled.any():
            raise ValueError("invalid supervised grouping inputs")
        w = family_weights(families[labeled], conf.family_power)
        model = DecisionTreeClassifier(
            max_depth=conf.depth, min_samples_leaf=conf.min_leaf, random_state=2025
        )
        model.fit(z[labeled], y[labeled], sample_weight=w)
        ids = model.apply(z)
        leaves, ix, sizes = np.unique(ids, return_inverse=True, return_counts=True)
        counts = np.zeros((len(leaves), 3), int)
        weighted = np.zeros_like(counts, float)
        np.add.at(counts, (ix[labeled], y[labeled]), 1)
        np.add.at(weighted, (ix[labeled], y[labeled]), w)
        prior = weighted.sum(axis=0) + 0.5
        prior /= prior.sum()
        t = model.tree_
        paths = {}

        def visit(node, path):
            if t.children_left[node] < 0:
                paths[node] = path
                return
            col, bound = names[t.feature[node]], float(t.threshold[node])
            for child, test in ((t.children_left[node], "<="), (t.children_right[node], ">")):
                visit(child, [*path, dict(feature=col, operator=test, threshold=bound)])

        visit(0, [])
        return cls(
            conf,
            TreeGroups(conf.view, model, leaves, sizes, counts, weighted, prior, [paths[i] for i in leaves]),
        )

    def predict(self, x):
        group = self.clusters.assign(x)
        return self.clusters.probabilities(group), group
