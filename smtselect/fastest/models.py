"""Predict the unique fastest solver using supervised and cluster-conditioned winner probabilities."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from smtselect.features import FEATURES
from smtselect.study.models import IDX, design
from .paper import PaperFeatures, PaperGroups, PaperModel

SEED = 2025
CLASSES = np.arange(3)
D = len(FEATURES)
METHODS = ("logistic", "extra", "forest", "boost", "mlp", "pairwise")
CLUSTER_K = (3, 6, 12)
AXES = (
    "dag_nodes",
    "active_vars",
    "assertions",
    "max_depth",
    "mean_var_uses",
    "max_poly_degree",
    "nonlinear_product_fraction",
    "max_log_abs_numeral",
    "shared_node_fraction",
    "equalities/dag_nodes",
    "inequalities/dag_nodes",
    "boolean_connectives/dag_nodes",
    "products/dag_nodes",
    "bool_vars/active_vars",
)
DELTA_BASE = ("dag_nodes", "active_vars", "assertions", "products", "equalities", "nonlinear_products")
DELTA = tuple("log_change_" + n for n in DELTA_BASE)
SPACES = {
    "size": ("dag_nodes", "active_vars", "max_depth", "mean_var_uses", "shared_node_fraction"),
    "nonlinear": (
        "max_poly_degree",
        "nonlinear_product_fraction",
        "products/dag_nodes",
        "max_log_abs_numeral",
    ),
    "boolean": (
        "boolean_connectives/dag_nodes",
        "bool_vars/active_vars",
        "equalities/dag_nodes",
        "inequalities/dag_nodes",
    ),
    "rewrite": (*DELTA, "max_poly_degree", "max_log_abs_numeral"),
}


def winners(wall, answered, limit):
    times = np.where(answered & (wall <= limit), wall, np.inf)
    best = times.min(axis=1)
    tied = (times == best[:, None]).sum(axis=1)
    labels = np.where(np.isfinite(best) & (tied == 1), times.argmin(axis=1), -1)
    return labels, times


def inputs(x, view):
    before = np.log1p(design(x[:, :D]))
    if view == "raw":
        return before
    after = np.log1p(design(x[:, D:]))
    return np.column_stack((before, after, after[:, :D] - before[:, :D]))


def axes(x, view):
    v = x[:, :D] if view == "raw" else x[:, D:]

    def col(name):
        return v[:, IDX[name]]

    nodes = np.maximum(1.0, col("dag_nodes"))
    bools = sum(col(n) for n in ("and_nodes", "or_nodes", "not_nodes", "implications", "ite_nodes"))
    return np.column_stack(
        [
            *(np.log1p(col(n)) for n in AXES[:6]),
            col("nonlinear_product_fraction"),
            col("max_log_abs_numeral"),
            col("shared_node_fraction"),
            col("equalities") / nodes,
            col("inequalities") / nodes,
            bools / nodes,
            col("products") / nodes,
            col("bool_vars") / np.maximum(1.0, col("active_vars")),
        ]
    )


def coordinates(x, view, space):
    z = axes(x, view)
    names = AXES
    if space == "rewrite":
        indexes = [IDX[n] for n in DELTA_BASE]
        delta = np.log1p(x[:, D:][:, indexes]) - np.log1p(x[:, :D][:, indexes])
        z = np.column_stack((z, delta))
        names = (*AXES, *DELTA)
    selected = SPACES.get(space, names)
    return z[:, [names.index(k) for k in selected]], selected


def class_prior(y):
    count = np.bincount(y[y >= 0], minlength=3).astype(float)
    if not count.sum():
        raise ValueError("no unique fastest solver in training fold")
    return (count + 0.5) / (count.sum() + 1.5)


def estimator(name):
    if name == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.2, max_iter=800, random_state=SEED))
    if name == "boost":
        return HistGradientBoostingClassifier(
            max_iter=100,
            max_leaf_nodes=12,
            min_samples_leaf=10,
            l2_regularization=2,
            early_stopping=False,
            random_state=SEED,
        )
    if name == "mlp":
        return make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(48, 24), max_iter=220, alpha=0.15, tol=0.0003, random_state=SEED
            ),
        )
    if name not in ("extra", "forest", "pairwise"):
        raise ValueError(name)
    cls = RandomForestClassifier if name == "forest" else ExtraTreesClassifier
    return cls(
        n_estimators=80, min_samples_leaf=4, max_features=0.75, max_depth=16, random_state=SEED, n_jobs=1
    )


@dataclass
class Head:
    model: object
    prior: np.ndarray

    def proba(self, z):
        if self.model is None:
            return np.broadcast_to(self.prior, (len(z), len(self.prior)))
        p = np.zeros((len(z), len(self.prior)))
        p[:, self.model.classes_.astype(int)] = self.model.predict_proba(z)
        return p


def head(name, z, y, labels):
    count = np.bincount(y, minlength=labels).astype(float)
    prior = (count + 0.5) / (count.sum() + 0.5 * labels)
    if np.count_nonzero(count) < 2:
        return Head(None, prior)
    model = estimator(name)
    model.fit(z, y)
    return Head(model, prior)


@dataclass
class Direct:
    name: str
    view: str
    heads: list

    @classmethod
    def fit(cls, name, view, x, y, times):
        z = inputs(x, view)
        if name != "pairwise":
            use = y >= 0
            return cls(name, view, [head(name, z[use], y[use], 3)])
        heads = []
        for a, b in combinations(range(3), 2):
            use = times[:, a] != times[:, b]
            heads.append(head(name, z[use], (times[use, a] < times[use, b]).astype(int), 2))
        return cls(name, view, heads)

    def predict(self, x):
        z = inputs(x, self.view)
        if self.name != "pairwise":
            return self.heads[0].proba(z)
        p = np.ones((len(x), 3))
        for (a, b), model in zip(combinations(range(3), 2), self.heads):
            beat = np.clip(model.proba(z)[:, 1], 0.001, 0.999)
            p[:, a] *= beat
            p[:, b] *= 1 - beat
        return p / p.sum(axis=1, keepdims=True)


@dataclass
class Groups:
    view: str
    space: str
    scaler: StandardScaler
    means: KMeans
    projection: np.ndarray | None
    latent_scaler: StandardScaler | None
    coordinate_names: tuple
    descriptive_centers: np.ndarray
    counts: np.ndarray
    sizes: np.ndarray
    prior: np.ndarray

    @classmethod
    def fit(cls, view, k, x, y, space="all"):
        z, names = coordinates(x, view, space)
        scaler = StandardScaler().fit(z)
        z = np.clip(scaler.transform(z), -8.0, 8.0)
        projected = z
        projection = latent_scaler = None
        used = y >= 0
        if space == "discriminant" and len(np.unique(y[used])) >= 2:
            lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(z[used], y[used])
            weights = lda.coef_ if len(lda.classes_) == 2 else lda.coef_ - lda.coef_.mean(axis=0)
            _, singular, directions = np.linalg.svd(weights, full_matrices=False)
            rank = int((singular > 1e-8).sum())
            if rank:
                projection = directions[:rank].T
                latent_scaler = StandardScaler().fit(z @ projection)
                projected = latent_scaler.transform(z @ projection)
        means = KMeans(
            n_clusters=min(k, len(np.unique(projected, axis=0))), n_init=10, random_state=SEED
        ).fit(projected)
        c = means.labels_
        counts = np.zeros((means.n_clusters, 3), int)
        np.add.at(counts, (c[used], y[used]), 1)
        centers = np.array([z[c == i].mean(axis=0) for i in range(means.n_clusters)])
        return cls(
            view,
            space,
            scaler,
            means,
            projection,
            latent_scaler,
            tuple(names),
            centers,
            counts,
            np.bincount(c, minlength=means.n_clusters),
            class_prior(y),
        )

    def assign(self, x):
        coords, _ = coordinates(x, self.view, self.space)
        z = np.clip(self.scaler.transform(coords), -8.0, 8.0)
        if self.projection is not None:
            z = self.latent_scaler.transform(z @ self.projection)
        return self.means.predict(z)

    def probabilities(self, groups):
        counts = self.counts[groups]
        return (counts + 8.0 * self.prior) / (counts.sum(axis=1, keepdims=True) + 8.0)


@dataclass(frozen=True)
class Config:
    view: str
    method: str
    k: int = 0
    mix: float = 0.0
    space: str = "all"

    @property
    def key(self):
        return f"{self.view}/{self.method}/k{self.k}/mix{self.mix:g}/{self.space}"


@dataclass
class Routing:
    config: Config
    direct: Direct | PaperModel | None
    clusters: Groups | PaperGroups | None
    prior: np.ndarray

    def predict(self, x):
        if self.config.mix == 1.0 or self.config.method == "majority":
            p = np.broadcast_to(self.prior, (len(x), 3))
        else:
            p = self.direct.predict(x)
        groups = None
        if self.clusters is not None:
            groups = self.clusters.assign(x)
            p = (1 - self.config.mix) * p + self.config.mix * self.clusters.probabilities(groups)
        return p, groups


def grid():
    yield Config("raw", "majority")
    for view in ("raw", "normalized"):
        for name in METHODS:
            yield Config(view, name)
        for k in CLUSTER_K:
            yield Config(view, "majority", k, 1.0)
            if view == "normalized":
                for name in METHODS:
                    for mix in (0.25, 0.5, 0.75):
                        yield Config(view, name, k, mix)
    for space in (*SPACES, "discriminant"):
        for k in (3, 6):
            yield Config("normalized", "majority", k, 1.0, space)
            yield Config("normalized", "pairwise", k, 0.5, space)
    for name in ("paper_pwc", "paper_ehm"):
        yield Config("normalized", name)
    for k in (3, 6):
        yield Config("normalized", "majority", k, 1.0, "pca35")
        yield Config("normalized", "paper_pwc", k, 0.5, "pca35")


def make(conf, x, y, times, heads, clusters, limit):
    direct = groups = None
    if conf.method.startswith("paper_") or conf.space == "pca35":
        if "paper_features" not in heads:
            transform = PaperFeatures.fit(x)
            heads["paper_features"] = transform, transform.transform(x)
        transform, z = heads["paper_features"]
    if conf.method != "majority":
        key = conf.view, conf.method
        if key not in heads:
            heads[key] = (
                PaperModel.fit(conf.method, transform, z, times, limit)
                if conf.method.startswith("paper_")
                else Direct.fit(conf.method, conf.view, x, y, times)
            )
        direct = heads[key]
    if conf.k:
        key = conf.view, conf.k, conf.space
        if key not in clusters:
            clusters[key] = (
                PaperGroups.fit(transform, z, conf.k, y, axes(x, "normalized"), AXES, class_prior(y))
                if conf.space == "pca35"
                else Groups.fit(conf.view, conf.k, x, y, conf.space)
            )
        groups = clusters[key]
    return Routing(conf, direct, groups, class_prior(y))
