"""Single-action learned success estimates for the large competition development set."""

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from smtselect.study.models import design


def transform(x):
    return np.log1p(design(x))


@dataclass
class OfficialRule:
    model: object
    anchor: int
    bias: float
    key: str

    def predict(self, z):
        if self.model is None:
            return np.full(len(z), self.anchor)
        value = self.model.predict(z)
        value[:, self.anchor] += self.bias + 1.0e-10
        return value.argmax(axis=1)


def fit(kind, target, augment, z, wall, answered, overhead, groups):
    success = answered & (wall + overhead[:, None] <= 1200.0)
    anchor = int((answered & (wall <= 1200.0)).sum(axis=0).argmax())
    key = f"{kind}/{target}/augment{int(augment)}"
    if kind == "fixed":
        return OfficialRule(None, anchor, 0.0, key)
    zz = []
    yy = []
    ww = []
    for cutoff, weight in [(1200.0, 1.0), (60.0, 0.15), (300.0, 0.25)] if augment else [(1200.0, 1.0)]:
        ok = success if cutoff == 1200.0 else answered & (wall + overhead[:, None] <= cutoff)
        mask = ok.any(axis=1) & ~ok.all(axis=1) if target == "contrast" else np.ones(len(z), bool)
        y = ok[mask].astype(float)
        if target == "contrast":
            y -= y.mean(axis=1, keepdims=True)
        _, group_id, n = np.unique(groups[mask], return_inverse=True, return_counts=True)
        w = n[group_id].astype(float) ** -0.25
        zz.append(z[mask])
        yy.append(y)
        ww.append(w / w.mean() * weight)
    xx, y, w = np.vstack(zz), np.vstack(yy), np.concatenate(ww)
    if kind == "tree":
        model = DecisionTreeRegressor(max_depth=7, min_samples_leaf=12, random_state=2025)
    elif kind in ("forest", "extra"):
        cls = RandomForestRegressor if kind == "forest" else ExtraTreesRegressor
        model = cls(
            n_estimators=56, min_samples_leaf=6, max_depth=18, max_features=0.85, n_jobs=1, random_state=2025
        )
    elif kind == "boost":
        model = XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.07, n_jobs=1, random_state=2025)
    else:
        est = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=150, early_stopping=True, random_state=2025)
        model = make_pipeline(StandardScaler(), est)
        model.fit(xx, y, mlpregressor__sample_weight=w)
        return OfficialRule(model, anchor, 0.0, key)
    model.fit(xx, y, sample_weight=w)
    return OfficialRule(model, anchor, 0.0, key)
