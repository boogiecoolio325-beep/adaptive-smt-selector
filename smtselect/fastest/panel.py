"""Five-family, label-guided routing experiment on independently timed canonical inputs."""

import argparse
import hashlib
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from smtselect.data import digest
from smtselect.study.data import read_table, writer

from .inputs import FIELDS, get_row, time_normalization
from .local import ROOT, measure

PANEL = ROOT / "panel"


def capped(rows, cap):
    families = defaultdict(list)
    for r in rows:
        families[r["instance"].split("/")[0]].append(r["instance"])
    return sorted(
        k
        for v in families.values()
        for k in sorted(v, key=lambda s: hashlib.sha256(s.encode()).digest())[:cap]
    )


def prepare_panel(cache, originals, workers):
    from .preprocess import FEATURE_COLUMNS

    if originals is None:
        raise ValueError("the archived QF_NIA formula directory is required")
    with ProcessPoolExecutor(workers) as pool:
        for stage in ("development", "test"):
            published = {r["instance"]: r for r in read_table(ROOT / f"{stage}_features.csv.gz")}
            keys = capped(published.values(), 256)
            tasks = [(k, originals / k, cache / "normalized" / k) for k in keys]
            with writer(PANEL / f"{stage}_features.csv.gz", FIELDS) as out:
                for row in pool.map(get_row, tasks, chunksize=2):
                    old = published[row["instance"]]
                    if any(
                        old[c] != row[c] for c in ("formula_sha256", "structure_sha256", "normalized_sha256")
                    ):
                        raise ValueError(f"unexpected formula identity: {row['instance']}")
                    if any(float(old[c]) != row[c] for c in FEATURE_COLUMNS):
                        raise ValueError(f"different online features: {row['instance']}")
                    out.writerow(row)
            if stage == "test":
                tasks = [(k, originals / k, published[k]["normalized_sha256"]) for k in keys]
                with writer(
                    PANEL / "normalization.csv.gz",
                    ["instance", "normalized_sha256", "normalization_s", "stage_s"],
                ) as out:
                    out.writerows(pool.map(time_normalization, tasks, chunksize=2))
            print(stage, len(keys), flush=True)


def check_panel_lock():
    for name, sha in json.loads((PANEL / "freeze.json").read_text()).items():
        if digest(PANEL / name) != sha:
            raise ValueError(f"panel freeze mismatch: {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "development", "fit", "test", "score"))
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--formulas", type=Path)
    parser.add_argument("--bins", nargs=3, metavar=("Z3", "CVC5", "YICES"))
    parser.add_argument("--workers", type=int, default=48)
    a = parser.parse_args()
    if a.stage == "prepare":
        prepare_panel(a.cache, a.formulas, a.workers)
    elif a.stage in ("development", "test"):
        if not a.bins or not a.cache:
            parser.error("measurements require --cache and --bins")
        if a.stage == "test":
            check_panel_lock()
            from smtselect.coverage.features import ROOT as COVERAGE

            coverage = COVERAGE / "panel"
            for name, checksum in json.loads((coverage / "freeze.json").read_text()).items():
                if digest(coverage / name) != checksum:
                    raise ValueError(f"coverage predictions must be locked before measurement: {name}")
        rows = read_table(PANEL / f"{a.stage}_features.csv.gz")
        for r in rows:
            if digest(a.cache / "normalized" / r["instance"]) != r["normalized_sha256"]:
                raise ValueError(f"wrong canonical input: {r['instance']}")
        measure(
            [r["instance"] for r in rows],
            a.cache / "normalized",
            PANEL / f"{a.stage}_runs.csv.gz",
            a.bins,
            a.workers,
        )
    elif a.stage == "fit":
        from .panel_fit import fit

        fit()
    else:
        from .panel_fit import score

        check_panel_lock()
        score()


if __name__ == "__main__":
    main()
