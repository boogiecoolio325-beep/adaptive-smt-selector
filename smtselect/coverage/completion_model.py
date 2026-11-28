"""Learn one successful action with set likelihood, ranking, or censored completion times."""

from dataclasses import dataclass

import numpy as np
import xgboost as xgb
from scipy.special import ndtr, softmax

from .context_model import centered

ENDPOINTS = np.array([1.0, 10.0, 60.0, 300.0, 1200.0])
SET_METHODS = ("regression", "set_likelihood", "ranking")
METHODS = (*SET_METHODS, "hazard", "aft")
DEPTHS = (4, 6)
ROUNDS = 280


def parameters(depth):
    return dict(max_depth=depth, eta=0.045, tree_method="hist", max_bin=64,
                min_child_weight=4, reg_lambda=8.0, colsample_bytree=0.65,
                seed=2028, nthread=1)


def action_features(x):
    return np.column_stack((np.repeat(x, 3, axis=0), np.tile(np.eye(3, dtype=np.float32), (len(x), 1))))


def set_derivatives(margins, successful, weights):
    probability = softmax(margins, axis=1)
    allowed = probability * successful
    conditional = allowed / np.maximum(allowed.sum(axis=1, keepdims=True), 1e-12)
    gradient = probability - conditional
    # This positive diagonal bound also covers the negative curvature of partial labels.
    hessian = np.maximum(2 * probability * (1 - probability), 1e-5)
    return (gradient * weights[:, None]).astype(np.float32), (hessian * weights[:, None]).astype(np.float32)


def risk_rows(times, limits):
    """Return fully observed, at-risk intervals. A short timeout creates no late labels."""
    lower = np.r_[-np.inf, ENDPOINTS[:-1]]
    event = np.isfinite(times) & (times <= limits[:, None])
    observed = (limits[:, None, None] >= ENDPOINTS) | (event[:, :, None] & (times[:, :, None] <= ENDPOINTS))
    at_risk = times[:, :, None] > lower
    row, solver, interval = np.nonzero(observed & at_risk)
    outcome = event[row, solver] & (times[row, solver] <= ENDPOINTS[interval])
    return row, solver, interval, outcome.astype(np.float32)


def risk_features(x, rows, solvers, intervals):
    return np.column_stack((x[rows], np.eye(3, dtype=np.float32)[solvers],
                            np.log1p(ENDPOINTS[intervals]).astype(np.float32)))


@dataclass
class CompletionHead:
    method: str
    models: object

    def scores(self, x):
        # Serving is always for the current three binaries. The final feature is the archive flag.
        x = np.column_stack((x, np.zeros(len(x), np.float32)))
        if isinstance(self.models, np.ndarray):
            return np.tile(self.models, (len(x), 1))
        if self.method == "hazard":
            values = np.empty((len(x), 3), np.float32)
            for start in range(0, len(x), 256):
                block = x[start:start + 256]
                rows = np.repeat(np.arange(len(block)), 3 * len(ENDPOINTS))
                solvers = np.tile(np.repeat(np.arange(3), len(ENDPOINTS)), len(block))
                intervals = np.tile(np.arange(len(ENDPOINTS)), len(block) * 3)
                h = self.models.predict(xgb.DMatrix(risk_features(block, rows, solvers, intervals)))
                h = np.clip(h.reshape(len(block), 3, len(ENDPOINTS)), 0, 1)
                values[start:start + len(block)] = 1 - np.prod(1 - h, axis=2)
            return values
        if self.method == "aft":
            data = xgb.DMatrix(x)
            return np.column_stack([ndtr((np.log(1200.0) - m.predict(data, output_margin=True)) / 1.5)
                                    for m in self.models])
        if self.method == "ranking":
            margins = self.models.predict(xgb.DMatrix(action_features(x))).reshape(len(x), 3)
            return softmax(margins, axis=1)
        return self.models.predict(xgb.DMatrix(x))


def fit_head(method, depth, x, times, limits, weights, archived):
    x = np.column_stack((x, np.asarray(archived, np.float32)))
    params = parameters(depth)
    if method == "hazard":
        row, solver, interval, outcome = risk_rows(times, limits)
        if len(np.unique(outcome)) == 1:
            return CompletionHead(method, np.full(3, outcome[0], np.float32))
        train = xgb.DMatrix(risk_features(x, row, solver, interval), label=outcome, weight=weights[row])
        model = xgb.train(dict(params, objective="binary:logistic"), train, num_boost_round=ROUNDS)
    elif method == "aft":
        models = []
        for solver in range(3):
            event = np.isfinite(times[:, solver]) & (times[:, solver] <= limits)
            lower = np.maximum(1e-4, np.where(event, times[:, solver], limits))
            upper = np.where(event, lower, np.inf)
            train = xgb.DMatrix(x, weight=weights, label_lower_bound=lower, label_upper_bound=upper)
            models.append(xgb.train(dict(params, objective="survival:aft", aft_loss_distribution="normal",
                                         aft_loss_distribution_scale=1.5), train, num_boost_round=ROUNDS))
        model = tuple(models)
    else:
        y = times <= limits[:, None]
        keep = y.any(axis=1) & ~y.all(axis=1)
        if not keep.any():
            return CompletionHead(method, np.full(3, 1 / 3, np.float32))
        x, y, w = x[keep], y[keep], weights[keep]
        if method == "ranking":
            train = xgb.DMatrix(action_features(x), label=y.reshape(-1).astype(np.float32),
                                group=np.full(len(x), 3), weight=w)
            model = xgb.train(dict(params, objective="rank:ndcg", lambdarank_pair_method="topk",
                                   lambdarank_num_pair_per_sample=1), train, num_boost_round=ROUNDS)
        elif method == "set_likelihood":
            train = xgb.DMatrix(x, label=np.zeros(len(x)), weight=w)

            def objective(margins, data):
                return set_derivatives(margins, y, data.get_weight())

            model = xgb.train(dict(params, objective="multi:softprob", num_class=3), train,
                              num_boost_round=ROUNDS, obj=objective)
        elif method == "regression":
            train = xgb.DMatrix(x, label=centered(y.astype(np.float32)), weight=w)
            model = xgb.train(dict(params, objective="reg:squarederror"), train, num_boost_round=ROUNDS)
        else:
            raise ValueError(method)
    return CompletionHead(method, model)


@dataclass
class CompletionPolicy:
    transform: object
    heads: tuple
    control: object
    full_weight: float
    learned_weight: float
    anchor: int
    kind: str = "completion"

    def scores(self, z, graph):
        x, _ = self.transform.views(z, graph, True, False)
        learned = np.zeros((len(z), 3))
        for strength, head in zip((1 - self.full_weight, self.full_weight), self.heads):
            if head is not None and strength:
                learned += strength * centered(head.scores(x))
        scores = (1 - self.learned_weight) * self.control.scores(z, graph) + self.learned_weight * learned
        scores[:, self.anchor] += 1e-9
        return scores

    def choose(self, z, graph):
        return self.scores(z, graph).argmax(axis=1)
