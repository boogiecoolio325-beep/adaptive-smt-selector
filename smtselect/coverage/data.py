"""Load structure and development supervision separately from evaluation labels."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from sklearn.model_selection import GroupKFold

from smtselect.fastest.local import ROOT as FAST, LOCAL, LIMIT
from smtselect.fastest.models import inputs
from smtselect.fastest.profiles import PROFILES
from smtselect.fastest.train import array, feature_index
from smtselect.study.data import ROOT as OLD, read_table
from smtselect.study.train import runtimes
from .features import ROOT, NAMES

SOURCES = {**PROFILES, "panel": (LIMIT, LOCAL)}
LOCAL_PROFILES = {"local", "panel"}


@lru_cache(maxsize=12)
def table(path):
    return feature_index(path)


def surface_design(z):
    return np.column_stack((np.log1p(z), z[:, 2:] / np.maximum(1.0, z[:, 1:2])))


@dataclass
class Instances:
    ids: list
    groups: np.ndarray
    xs: dict
    costs: dict
    wall: np.ndarray | None
    answered: np.ndarray | None
    limit: float

    def folds(self):
        split = GroupKFold(4)
        return list(split.split(self.groups, groups=self.groups))


def load(source, development):
    cap, names = SOURCES[source]
    loc = source in LOCAL_PROFILES
    stage = "development" if development else "test"
    root = FAST / source
    if source == "panel":
        keys = [r["instance"] for r in read_table(root / f"{stage}_features.csv.gz")]
    else:
        keys = [
            r["instance"]
            for r in read_table(root / ("development.csv.gz" if development else "test_ids.csv.gz"))
        ]
    path = (
        root if source == "panel" or (source == "local" and not development) else FAST
    ) / f"{stage}_features.csv.gz"
    rich = table(path)
    lexical = table(
        ROOT / (("elster" if source == "local" and not development else stage) + "_surface.csv.gz")
    )
    raw = np.array([[float(lexical[k][n]) for n in NAMES] for k in keys])
    x = array([rich[k] for k in keys])
    xs = dict(surface=surface_design(raw), full=inputs(x, "normalized"))
    rich_s = np.array([float(rich[k]["feature_s"]) for k in keys])
    lex_s = np.array([float(lexical[k]["surface_s"]) for k in keys])
    if loc and not development:
        common = table(root / "normalization.csv.gz")
        stage_s = np.array([float(common[k]["stage_s"]) for k in keys])
        norm_s = np.array([float(common[k]["normalization_s"]) for k in keys])
    elif loc:
        stage_s = np.zeros(len(keys))
        norm_s = np.array([float(lexical[k]["normalization_s"]) for k in keys])
    else:
        norm_s = stage_s = np.zeros(len(keys))
    costs = dict(full=rich_s + stage_s, surface=lex_s + norm_s + stage_s, fixed=norm_s + stage_s)
    wall = ans = None
    if development:
        label = table(root / ("development_labels.csv.gz" if source == "panel" else "development.csv.gz"))
        wall, ans = runtimes([label[k] for k in keys], names)
    return Instances(keys, np.array([k.split("/")[0] for k in keys]), xs, costs, wall, ans, cap)


def test_outcomes(source, ids):
    base = OLD if source in ("cav25", "comp24") else FAST
    outcomes = table(base / source / "test_labels.csv.gz")
    return runtimes([outcomes[k] for k in ids], SOURCES[source][1])
