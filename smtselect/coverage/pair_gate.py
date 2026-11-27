"""Choose between two solvers and test the third's predicted advantage, using only formula features."""

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from xgboost import XGBClassifier

from .motifs import WIDTH

# Positive directions in SOLVERS order: Yices2 over Z3, cvc5 over Z3, cvc5 over Yices2.
PAIRS = ((2, 0), (1, 0), (1, 2))


@dataclass
class Preferences:
    models: list

    def predict(self, z):
        x = z[:, :-WIDTH]
        scores = []
        for model, factor, prior in self.models:
            if model is None:
                scores.append(np.full(len(x), prior))
            else:
                p = model.predict_proba(x)[:, 1]
                # Undo the minority weighting used to fit the tree splits.
                scores.append(p / (p + (1.0 - p) * factor))
        return np.column_stack(scores)


def fit(kind, z, labels, weights):
    x = z[:, :-WIDTH]
    models = []
    for i, j in PAIRS:
        differ = labels[:, i] != labels[:, j]
        wins = labels[differ, i]
        w = weights[differ]
        pos, neg = w[wins].sum(), w[~wins].sum()
        if not pos or not neg:
            models.append((None, 1.0, (pos + 1.0) / (pos + neg + 2.0)))
            continue
        factor = float(np.sqrt(neg / pos))
        adjusted = np.where(wins, factor, 1.0) * w
        if kind == "extra":
            model = ExtraTreesClassifier(
                n_estimators=96, max_depth=18, min_samples_leaf=3, max_features=0.5,
                random_state=2026, n_jobs=1,
            )
        else:
            model = XGBClassifier(
                n_estimators=100, max_depth=4, max_bin=48, learning_rate=0.065,
                colsample_bytree=0.55, reg_lambda=4.0, random_state=2026, n_jobs=1,
            )
        model.fit(x[differ], wins.astype(int), sample_weight=adjusted)
        models.append((model, factor, 0.0))
    return Preferences(models)


def route(scores, threshold):
    yices = scores[:, 0] > 0.5
    cvc5 = np.where(yices, scores[:, 2], scores[:, 1]) > threshold
    return np.where(cvc5, 1, np.where(yices, 2, 0))


@dataclass
class PairGate:
    long: Preferences | None
    early: Preferences | None
    long_weight: float
    threshold: float
    kind = "pair_gate"

    def choose(self, z):
        if self.long is None:
            scores = self.early.predict(z)
        elif self.early is None:
            scores = self.long.predict(z)
        else:
            scores = self.long_weight * self.long.predict(z) + (1 - self.long_weight) * self.early.predict(z)
        return route(scores, self.threshold)
