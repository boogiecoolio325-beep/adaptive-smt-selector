"""Isolate development labels and test membership before winner classifiers are fitted."""

import argparse
import gzip
from collections import defaultdict
from pathlib import Path

import ijson
import numpy as np
from sklearn.model_selection import GroupKFold

from smtselect.data import download
from smtselect.study.data import (
    ROOT as PREVIOUS,
    SOURCES as ORIGINAL,
    VALID,
    label_fields,
    put_json,
    read_table,
    writer,
)
from .local import ROOT, LOCAL, LIMIT

ARCHIVES = {
    "comp22": (
        "2022",
        "3794b37f84851c3f0404b3bfa3966dec1e051b4608a84ab2cd5fa2b0b96d7cfd",
        (
            "z3-4.8.17_default",
            "cvc5-default-2022-07-02-b15e116-wrapped_sq",
            "Yices 2.6.2 for SMTCOMP 2021_default",
        ),
    ),
    "comp23": (
        "2023",
        "b3c0a11cf7cbf4aef8d6a93c81c8da018aadf7603b425d4a95f16efdabd1f680",
        ("z3alpha_default", "cvc5-default-2023-05-16-ea045f305_sq", "Yices 2 for SMTCOMP 2023_default"),
    ),
}
URL = "https://raw.githubusercontent.com/SMT-COMP/smt-comp.github.io/1f335956303e6f7057a9dc1ccadbc65a9d433a7d/data/results-sq-{}.json.gz"
PROFILES = {**ORIGINAL, **{name: (1200.0, a[2]) for name, a in ARCHIVES.items()}, "local": (LIMIT, LOCAL)}


def competition(source, cache, selected=None):
    year, checksum, names = ARCHIVES[source]
    runs = defaultdict(dict)
    with gzip.open(download(cache, URL.format(year), checksum), "rb") as src:
        for row in ijson.items(src, "results.item", use_float=True):
            file, s = row["file"], row["solver"]
            if (
                row["track"] != "SingleQuery"
                or file["incremental"]
                or file["logic"] != "QF_NIA"
                or s not in names
            ):
                continue
            key = "/".join([*file["family"], file["name"]])
            if selected is not None and key not in selected:
                continue
            if s in runs[key]:
                raise ValueError(f"duplicate run: {s}/{key}")
            runs[key][s] = None if selected is None else (row["result"], float(row["wallclock_time"]))
    return {k: v for k, v in runs.items() if len(v) == len(names)}


def collapse_local(path):
    indexed = defaultdict(dict)
    for row in read_table(path):
        key, solver = row["instance"], row["solver"]
        k = (solver, int(row["repeat"]))
        if k in indexed[key]:
            raise ValueError(f"duplicate repeat: {key}/{k}")
        indexed[key][k] = (row["result"], float(row["seconds"]))
    runs = {}
    for key, trials in indexed.items():
        if len(trials) != 9 or {s for s, _ in trials.values()} >= VALID:
            raise ValueError(f"invalid trial set: {key}")
        runs[key] = {}
        for solver in LOCAL:
            series = [trials[solver, rep] for rep in range(3)]
            values = [t if s in VALID and t <= LIMIT else np.inf for s, t in series]
            median = float(np.median(values))
            if np.isfinite(median):
                runs[key][solver] = next(s for s, _ in series if s in VALID), median
            else:
                runs[key][solver] = "unsolved", float(np.median([t for _, t in series]))
    return runs


def encode(key, entries, names):
    if set(entries) != set(names) or {s for s, _ in entries.values()} >= VALID:
        raise ValueError(f"missing or contradictory answers: {key}")
    row = {"instance": key}
    for s, (status, t) in entries.items():
        if not np.isfinite(t) or t < 0:
            raise ValueError(f"invalid timing: {key}/{s}")
        row.update({f"{s}_result": status, f"{s}_wall_s": t})
    return row


def assemble(cache):
    shared = {
        side: {r["instance"] for r in read_table(ROOT / f"{side}_features.csv.gz")}
        for side in ("development", "test")
    }
    accounting = {}
    for src, (_, names) in PROFILES.items():
        dest = ROOT / src
        if src in ORIGINAL:
            rows = {r["instance"]: r for r in read_table(PREVIOUS / src / "development.csv.gz")}
            testids = {r["instance"] for r in read_table(PREVIOUS / src / "test_features.csv.gz")}
        elif src in ARCHIVES:
            members = set(competition(src, cache))
            chosen = shared["development"] & members
            rows = {k: encode(k, v, names) for k, v in competition(src, cache, chosen).items()}
            testids = members
        else:
            rows = {
                k: encode(k, v, names) for k, v in collapse_local(dest / "development_runs.csv.gz").items()
            }
            testids = {r["instance"] for r in read_table(dest / "test_features.csv.gz")}
        ids = sorted(set(rows) & shared["development"])
        hold = sorted(testids if src == "local" else testids & shared["test"])
        groups = [k.split("/")[0] for k in ids]
        if set(groups) & {k.split("/")[0] for k in hold}:
            raise ValueError("train/test families overlap")
        folds = np.zeros(len(ids), int)
        for f, (_, idx) in enumerate(GroupKFold(4).split(folds, groups=groups)):
            folds[idx] = f
        fields = label_fields(names)
        with writer(dest / "development.csv.gz", ["instance", "fold", *fields]) as out:
            for key, fold in zip(ids, folds):
                out.writerow(dict(instance=key, fold=fold, **{c: rows[key][c] for c in fields}))
        with writer(dest / "test_ids.csv.gz", ["instance"]) as out:
            out.writerows({"instance": key} for key in hold)
        accounting[src] = dict(
            development=len(ids),
            test=len(hold),
            development_families=len(set(groups)),
            test_families=len({k.split("/")[0] for k in hold}),
        )
    put_json(ROOT / "samples.json", accounting)
    print(accounting, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archives", type=Path, required=True)
    assemble(p.parse_args().archives)
