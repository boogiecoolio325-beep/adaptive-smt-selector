"""Partial-label routing with an auxiliary per-solver completion curve and a SAT/UNSAT head."""

from dataclasses import dataclass
import numpy as np
from scipy.special import expit, softmax
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler

from .motifs import WIDTH

CUTOFFS = np.array([30.0, 120.0, 600.0, 1200.0])


def partial_gradient(logits, success):
    probability = softmax(logits, axis=1)
    accepted = probability * success
    mass = accepted.sum(axis=1, keepdims=True)
    mask = success.any(axis=1) & ~success.all(axis=1)
    return (probability - accepted / np.maximum(mass, 1.0e-20)) * mask[:, None]


@dataclass
class Encoder:
    scaler: object
    projection: object
    reduced_scaler: object

    @classmethod
    def fit(cls, z):
        base = z[:, :-WIDTH]
        scaler = StandardScaler().fit(base)
        projection = TruncatedSVD(n_components=32, random_state=35).fit(z[:, -WIDTH:])
        gs = StandardScaler().fit(projection.transform(z[:, -WIDTH:]))
        return cls(scaler, projection, gs)

    def transform(self, z):
        a = self.scaler.transform(z[:, :-WIDTH])
        b = self.reduced_scaler.transform(self.projection.transform(z[:, -WIDTH:]))
        return np.clip(np.column_stack((a, b)), -6, 6).astype(np.float32)


@dataclass
class Network:
    params: list

    @classmethod
    def fit(cls, z, success, curve, sat, weight, seed):
        rng = np.random.default_rng(seed)
        sizes = (z.shape[1], 64, 32, 16)
        params = []
        for d, n in zip(sizes, sizes[1:]):
            params.extend(
                [(rng.normal(size=(d, n)) * np.sqrt(2 / d)).astype(np.float32), np.zeros(n, np.float32)]
            )
        net = cls(params)
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        informative = success.any(axis=1) & ~success.all(axis=1)
        # Balance the two heads without downsampling the many jointly solved formulas.
        correction = min(20.0, len(z) / max(1, informative.sum()))
        step = 0
        for epoch in range(45):
            order = rng.permutation(len(z))
            lr = 0.0015 * (0.35 + 0.65 * (1 - epoch / 45))
            for pos in range(0, len(order), 128):
                ix = order[pos : pos + 128]
                x = z[ix]
                h1, h2, logits = net.forward(x)
                main = partial_gradient(logits[:, :3], success[ix]) * correction
                auxiliary = (expit(logits[:, 3:15]) - curve[ix]) * 0.65 / 12
                truth = sat[ix]
                polarity = (expit(logits[:, 15]) - np.maximum(0, truth)) * (truth >= 0) * 0.12
                out = np.column_stack((main, auxiliary, polarity))
                out *= weight[ix, None] / len(ix)
                d2 = (out @ params[4].T) * (h2 > 0)
                d1 = (d2 @ params[2].T) * (h1 > 0)
                gradients = (x.T @ d1, d1.sum(axis=0), h1.T @ d2, d2.sum(axis=0), h2.T @ out, out.sum(axis=0))
                step += 1
                for j, (p, g) in enumerate(zip(params, gradients)):
                    if j % 2 == 0:
                        g = g + 1.0e-4 * p
                    m[j] = 0.9 * m[j] + 0.1 * g
                    v[j] = 0.999 * v[j] + 0.001 * g * g
                    p -= lr * (m[j] / (1 - 0.9**step)) / (np.sqrt(v[j] / (1 - 0.999**step)) + 1.0e-8)
        return net

    def forward(self, z):
        a, b, c, d, e, f = self.params
        h1 = np.maximum(0, z @ a + b)
        h2 = np.maximum(0, h1 @ c + d)
        return h1, h2, h2 @ e + f

    def scores(self, z):
        logits = self.forward(z)[2]
        return softmax(logits[:, :3], axis=1), expit(logits[:, [6, 10, 14]])


@dataclass
class Router:
    encoder: Encoder
    networks: list
    forest: object
    anchor: int
    mode: str = "partial"
    bias: float = 0.0

    def components(self, z):
        compressed = self.encoder.transform(z)
        pred = [net.scores(compressed) for net in self.networks]
        partial, curve = (np.mean([v[j] for v in pred], axis=0) for j in (0, 1))
        forest = self.forest.predict(z[:, :-WIDTH])
        return dict(
            partial=partial,
            curve=curve,
            forest=forest,
            combined=0.5 * partial + 0.5 * forest,
            curve_forest=0.5 * curve + 0.5 * forest,
        )

    def predict(self, z):
        if self.mode == "fixed":
            return np.full(len(z), self.anchor)
        s = self.components(z)[self.mode]
        s[:, self.anchor] += self.bias + 1e-8
        return s.argmax(axis=1)


def encode(raw, theory, motifs):
    from .rewrite_model import encode as structure
    from .official_model import transform

    h = motifs.reshape(-1, 4, WIDTH // 4)
    h = np.sqrt(h / np.maximum(1, h.sum(axis=2, keepdims=True)))
    return np.column_stack((transform(raw), structure(theory), h.reshape(len(raw), -1))).astype(np.float32)


def fit(z, wall, answered, overhead, polarity, group):
    from sklearn.ensemble import RandomForestRegressor

    elapsed = wall + overhead[:, None]
    curve = (answered[:, :, None] & (elapsed[:, :, None] <= CUTOFFS)).reshape(len(z), 12).astype(np.float32)
    ok = answered & (elapsed <= 1200.0)
    anchor = int((answered & (wall <= 1200.0)).sum(axis=0).argmax())
    _, idx, size = np.unique(group, return_inverse=True, return_counts=True)
    weight = size[idx].astype(np.float32) ** -0.25
    weight /= weight.mean()
    encoder = Encoder.fit(z)
    nn_x = encoder.transform(z)
    nets = [Network.fit(nn_x, ok, curve, polarity, weight, seed) for seed in (19, 73)]
    informative = ok.any(axis=1) & ~ok.all(axis=1)
    target = ok[informative].astype(float)
    target -= target.mean(axis=1, keepdims=True)
    forest = RandomForestRegressor(
        n_estimators=80, min_samples_leaf=5, max_depth=18, max_features=0.8, n_jobs=1, random_state=2025
    )
    if informative.any():
        forest.fit(z[informative, :-WIDTH], target, sample_weight=weight[informative])
    else:
        forest.fit(z[:1, :-WIDTH], np.zeros((1, 3)))
    return Router(encoder, nets, forest, anchor)
