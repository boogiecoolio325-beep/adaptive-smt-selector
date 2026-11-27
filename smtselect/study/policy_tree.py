"""A shallow policy tree splitting on the empirical cost of the selected action."""
from dataclasses import dataclass

import numpy as np


@dataclass
class Node:
    value: np.ndarray
    feature: int = -1
    threshold: float = 0.
    left: object = None
    right: object = None


class RegretTree:
    def __init__(self, depth, leaf):
        self.depth, self.leaf = depth, leaf

    def fit(self, x, y, sample_weight):
        prior = np.average(y, axis=0, weights=sample_weight)
        # Sixteen pseudo-observations of the training cost for each action.
        smoothing = 16 * prior
        penalty = smoothing - smoothing.min()
        def grow(indices, depth):
            z, w = x[indices], sample_weight[indices]
            costs = y[indices] * w[:, None]
            total = costs.sum(axis=0)
            node = Node((total + smoothing) / (w.sum() + 16))
            if not depth or len(indices) < 2 * self.leaf:
                return node
            best = (total + penalty).min()
            winner = None
            for j in range(z.shape[1]):
                order = np.argsort(z[:, j], kind="stable")
                values = z[order, j]
                splits = np.flatnonzero(values[:-1] < values[1:]) + 1
                splits = splits[(splits >= self.leaf) & (len(values) - splits >= self.leaf)]
                if not len(splits):
                    continue
                left = np.cumsum(costs[order], axis=0)[splits - 1]
                score = (left + penalty).min(axis=1) + (total - left + penalty).min(axis=1)
                i = score.argmin()
                if score[i] < best - 1e-9:
                    best = score[i]
                    k = splits[i]
                    winner = j, (values[k - 1] + values[k]) / 2.
            if winner is not None:
                node.feature, node.threshold = winner
                choose = z[:, node.feature] <= node.threshold
                node.left = grow(indices[choose], depth - 1)
                node.right = grow(indices[~choose], depth - 1)
            return node
        self.root = grow(np.arange(len(x)), self.depth)
        return self

    def predict(self, x):
        result = np.empty((len(x), len(self.root.value)))
        def visit(node, indices):
            if len(indices) == 0:
                return
            if node.feature == -1:
                result[indices] = node.value
                return
            choose = x[indices, node.feature] <= node.threshold
            visit(node.left, indices[choose])
            visit(node.right, indices[~choose])
        visit(self.root, np.arange(len(x)))
        return result
