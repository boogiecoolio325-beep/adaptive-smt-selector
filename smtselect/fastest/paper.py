"""QF_NIA adaptation of Scott et al., MachSMT sections 2.1 and 3.1–3.2."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.special import expit
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import AdaBoostClassifier, AdaBoostRegressor
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from smtselect.features import FEATURES

SEED = 2025


@dataclass
class PaperFeatures:
    scaler: StandardScaler
    polynomial: PolynomialFeatures
    pca: PCA

    @classmethod
    def fit(cls, x):
        z = x[:, len(FEATURES) :]
        scaler = StandardScaler().fit(z)
        polynomial = PolynomialFeatures(degree=2, include_bias=False)
        expanded = polynomial.fit_transform(scaler.transform(z))
        pca = PCA(n_components=min(35, *expanded.shape), svd_solver="randomized", random_state=SEED).fit(
            expanded
        )
        return cls(scaler, polynomial, pca)

    def transform(self, x):
        return self.pca.transform(self.polynomial.transform(self.scaler.transform(x[:, len(FEATURES) :])))


@dataclass
class Stumps:
    features: np.ndarray
    levels: np.ndarray
    left: np.ndarray
    right: np.ndarray
    weights: np.ndarray

    @classmethod
    def fit(cls, z, y):
        if len(np.unique(y)) < 2:
            p = (float(y.sum()) + 0.5) / (len(y) + 1.0)
            return p
        fitted = AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=1), n_estimators=200, random_state=SEED
        ).fit(z, y)
        col, level, lo, hi = [], [], [], []
        for est in fitted.estimators_:
            node = est.tree_
            col.append(max(0, int(node.feature[0])))
            level.append(node.threshold[0])
            left = max(0, node.children_left[0])
            right = max(0, node.children_right[0])
            lo.append(node.value[left, 0].argmax())
            hi.append(node.value[right, 0].argmax())
        obj = cls(
            np.array(col),
            np.array(level),
            np.array(lo),
            np.array(hi),
            fitted.estimator_weights_[: len(col)].copy(),
        )
        if not np.allclose(obj.predict(z), fitted.predict_proba(z)[:, 1]):
            raise ValueError("deployment votes differ from the trained AdaBoost pairwise classifier")
        return obj

    def predict(self, z):
        vote = np.where(z[:, self.features].astype(np.float32) <= self.levels, self.left, self.right)
        fraction = (vote @ self.weights) / self.weights.sum()
        return expit(2 * (2 * fraction - 1))


@dataclass
class PaperModel:
    mode: str
    transform: PaperFeatures
    models: list

    @classmethod
    def fit(cls, name, transform, z, times, limit):
        models = []
        if name == "paper_pwc":
            for a, b in combinations(range(3), 2):
                ok = times[:, a] != times[:, b]
                models.append(Stumps.fit(z[ok], (times[ok, a] < times[ok, b]).astype(int)))
        else:
            target = np.where(np.isfinite(times), times / (2 * limit), 1.0)
            for column in target.T:
                if np.all(column == column[0]):
                    models.append(float(column[0]))
                else:
                    models.append(
                        AdaBoostRegressor(n_estimators=200, loss="linear", random_state=SEED).fit(z, column)
                    )
        return cls(name, transform, models)

    def predict(self, x):
        z = self.transform.transform(x)
        if self.mode == "paper_ehm":
            costs = np.column_stack(
                [np.full(len(x), h) if np.isscalar(h) else h.predict(z) for h in self.models]
            )
            scores = 1.0 / np.maximum(1e-6, costs)
        else:
            scores = np.zeros((len(x), 3))
            for (a, b), h in zip(combinations(range(3), 2), self.models):
                p = np.full(len(x), h) if np.isscalar(h) else h.predict(z)
                wins = p > 0.5
                scores[:, a] += wins + 0.01 * p
                scores[:, b] += ~wins + 0.01 * (1 - p)
        return scores / scores.sum(axis=1, keepdims=True)


@dataclass
class PaperGroups:
    transform: PaperFeatures
    means: KMeans
    counts: np.ndarray
    sizes: np.ndarray
    prior: np.ndarray
    descriptive_centers: np.ndarray
    coordinate_names: tuple

    @classmethod
    def fit(cls, transform, z, k, y, descriptors, names, prior):
        km = KMeans(n_clusters=min(k, len(np.unique(z, axis=0))), n_init=10, random_state=SEED).fit(z)
        counts = np.zeros((km.n_clusters, 3), int)
        tagged = y >= 0
        np.add.at(counts, (km.labels_[tagged], y[tagged]), 1)
        stand = np.clip(StandardScaler().fit_transform(descriptors), -8, 8)
        centers = np.array([stand[km.labels_ == i].mean(axis=0) for i in range(km.n_clusters)])
        return cls(
            transform, km, counts, np.bincount(km.labels_, minlength=km.n_clusters), prior, centers, names
        )

    def assign(self, x):
        return self.means.predict(self.transform.transform(x))

    def probabilities(self, groups):
        counts = self.counts[groups]
        return (counts + 8 * self.prior) / (counts.sum(axis=1, keepdims=True) + 8)
