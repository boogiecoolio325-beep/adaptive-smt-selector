"""Use formula similarity to decide how much to trust solver performance from a known benchmark family."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import StandardScaler, normalize

from .context_model import logs, projection
from .motifs import WIDTH

BASES = ("fixed", "cluster24", "cluster64", "extra", "boost")


def options():
    for kind in BASES:
        yield "baseline", kind, 0, 0.0, None, 0
    for decay in (32, 128):
        yield "prior", "", decay, 0.0, None, 0
        for cutoff in (0.85, 1.1, 1.5):
            for strength in (0, 12):
                yield "local", "", decay, cutoff, None, strength
                for weight in (0.5, 1.5):
                    yield "blend", "boost", decay, cutoff, weight, strength
            for margin in (0.12, 0.3, None):
                yield "guard", "boost", decay, cutoff, margin, 0


def structure(z, graph):
    projected = (normalize(logs(graph)) @ projection(graph.shape[1], 64)).toarray()
    old = sparse.csr_matrix(z[:, -WIDTH:]) @ projection(WIDTH, 32)
    return np.column_stack((0.70 * normalize(projected), 0.35 * normalize(old.toarray()))).astype(np.float32)


def positions(z, shape, scaler):
    numeric = normalize(np.clip(scaler.transform(z[:, :-2*WIDTH]), -6, 6))
    return np.column_stack((shape, 0.52 * numeric)).astype(np.float32)


def distances(x, centers):
    x, centers = x.astype(np.float64), centers.astype(np.float64)
    squared = np.sum(x*x, axis=1)[:, None] + np.sum(centers*centers, axis=1) - 2 * (x @ centers.T)
    return np.sqrt(np.maximum(0, squared))


def prefer(values, anchor):
    scores = np.array(values, dtype=float, copy=True)
    scores[..., anchor] += 1e-9
    return scores.argmax(axis=-1)


@dataclass
class Regions:
    scaler: StandardScaler
    centers: np.ndarray
    radii: np.ndarray
    wins: np.ndarray
    unions: np.ndarray
    family_wins: np.ndarray
    family_unions: np.ndarray
    anchor: int

    @classmethod
    def fit(cls, z, shape, good, family):
        names, group, sizes = np.unique(family, return_inverse=True, return_counts=True)
        scaler = StandardScaler().fit(z[:, :-2*WIDTH], sample_weight=1/np.sqrt(sizes[group]))
        embedded = positions(z, shape, scaler)
        centers, radii, wins, unions = [], [], [], []
        family_wins, family_unions = [], []
        for j, _ in enumerate(names):
            selected = group == j
            x, y = embedded[selected], good[selected]
            family_wins.append(y.sum(axis=0))
            family_unions.append(y.any(axis=1).sum())
            k = min(12, max(1, len(x)//64))
            if k > 1:
                rule = MiniBatchKMeans(n_clusters=k, n_init=2, batch_size=256, random_state=3181)
                partition = rule.fit_predict(x)
                center = rule.cluster_centers_
            else:
                center = x.mean(axis=0, keepdims=True)
                partition = np.zeros(len(x), dtype=int)
            d = distances(x, center)
            for c in np.unique(partition):
                members = partition == c
                centers.append(center[c])
                radii.append(max(0.08, np.quantile(d[members, c], 0.90)))
                wins.append(y[members].sum(axis=0))
                unions.append(y[members].any(axis=1).sum())
        return cls(scaler, np.stack(centers), np.array(radii), np.stack(wins), np.array(unions),
                   np.stack(family_wins), np.array(family_unions), int(good.sum(axis=0).argmax()))

    def nearest(self, z, shape):
        scaled = np.round(distances(positions(z, shape, self.scaler), self.centers) / self.radii, 8)
        ix = scaled.argmin(axis=1)
        return ix, scaled[np.arange(len(z)), ix]

    def prior(self, decay):
        weight = 1 / (self.family_unions + decay)
        probs = (self.family_wins * weight[:, None]).sum(axis=0) / max(1e-12, (self.family_unions*weight).sum())
        return probs - probs.mean()

    def actions(self, spec, nearest, raw=None):
        mode, _, decay, threshold, parameter, strength = spec
        group, distance = nearest
        prior = self.prior(decay)
        safe = int(prefer(prior, self.anchor))
        if mode == "prior":
            return np.full(len(group), safe)
        outside = distance > threshold
        if mode == "guard":
            base = prefer(raw, self.anchor)
            override = outside if parameter is None else outside & (raw.max(axis=1) - raw[:, safe] < parameter)
            return np.where(override, safe, base)
        if mode not in ("local", "blend"):
            raise ValueError("unknown family rule " + mode)
        counts = self.wins[group]
        local = (counts - counts.mean(axis=1, keepdims=True) + strength * prior)
        local /= np.maximum(1, self.unions[group] + strength)[:, None]
        score = local if mode == "local" else raw + parameter * local
        return np.where(outside, safe, prefer(score, safe))


@dataclass
class FamilyPolicy:
    regions: Regions
    spec: tuple
    original: object = None
    kind: str = "family_regions"

    def choose(self, z, graph):
        near = self.regions.nearest(z, structure(z, graph))
        raw = self.original.scores(z) if self.original is not None else None
        return self.regions.actions(self.spec, near, raw)
