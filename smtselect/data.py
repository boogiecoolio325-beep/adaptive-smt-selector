"""Join the pinned SMT-COMP results with the corresponding original SMT-LIB files."""

import argparse
import csv
import gzip
import hashlib
import io
import math
import os
import shutil
import subprocess
import tarfile
import tempfile
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path, PurePosixPath

import ijson

from .features import FEATURES, extract

SOLVERS = ("Z3-alpha-base", "cvc5", "Yices2")
LIMIT = 1200.0
UNSOLVED = {"Timeout", "OutOfMemory", "unknown"}
EXPECTED = 12278
RESULTS_URL = ("https://raw.githubusercontent.com/SMT-COMP/smt-comp.github.io/"
               "3aaaab1ef50b3d9f69874bdc64bf46846de97e38/data/results-sq-2025.json.gz")
FORMULAS_URL = "https://zenodo.org/records/15493090/files/QF_NIA.tar.zst"
RESULTS_SHA = "d79dd5d693e9cc645817ecbcad8ccc3cb92fba97418dbe011be3f181a6dd4a1e"
FORMULAS_SHA = "4d40ff1ea0c517db1ed80fb5204109c941924d826c4bc173bedb3946eec5013d"
DATASET = Path("data/qf_nia_2025.csv.gz")
DATASET_2026 = Path("data/qf_nia_2026.csv.gz")
SOLVERS_2026 = ("Z3-alpha2-base", "cvc5", "Yices2")
SOURCES = {
    2025: (RESULTS_URL, RESULTS_SHA, SOLVERS, EXPECTED),
    2026: ("https://raw.githubusercontent.com/SMT-COMP/smt-comp.github.io/"
           "6e327cced1289e0925bb444de23ebc24f45db6a0/data/results-sq-2026.json.gz",
           "7abe5cadf800cc84db00506f85176378f714cdaa8c02a0e491059835f5039c58",
           SOLVERS_2026, 2855),
}


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def download(cache, url, checksum):
    path = cache / url.rsplit("/", 1)[1]
    if path.is_file() and digest(path) == checksum:
        return path
    with tempfile.NamedTemporaryFile(dir=cache, delete=False) as out:
        temp = Path(out.name)
        try:
            with urllib.request.urlopen(url, timeout=120) as src:
                shutil.copyfileobj(src, out)
            out.flush()
            if digest(temp) != checksum:
                raise ValueError(f"SHA-256 mismatch for {url}")
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)
    return path


def read_runs(path, solvers, expected):
    runs = {}
    with gzip.open(path, "rb") as src:
        for row in ijson.items(src, "results.item", use_float=True):
            file = row["file"]
            solver = row["solver"]
            if (row["track"] != "SingleQuery" or file["incremental"]
                    or file["logic"] != "QF_NIA" or solver not in solvers):
                continue
            parts = [*file["family"], file["name"]]
            if any(not p or p in (".", "..") or "/" in p for p in parts):
                raise ValueError(f"invalid benchmark ID {parts}")
            key = "/".join(parts)
            records = runs.setdefault(key, {})
            if solver in records:
                raise ValueError(f"duplicate record for {key} / {solver}")
            status, wall = row["result"], row["wallclock_time"]
            if status not in {"sat", "unsat"} | UNSOLVED or not math.isfinite(wall) or wall < 0:
                raise ValueError(f"invalid run for {key} / {solver}")
            records[solver] = status, wall
    for key, entries in runs.items():
        if set(entries) != set(solvers):
            raise ValueError(f"incomplete portfolio for {key}")
        if {status for status, _ in entries.values()} >= {"sat", "unsat"}:
            raise ValueError(f"disagreeing answers for {key}")
    if len(runs) != expected:
        raise ValueError(f"expected {expected} matched benchmarks, found {len(runs)}")
    return runs


def unpack_selected(archive, dest, keys):
    found = set()
    prefix = PurePosixPath("non-incremental/QF_NIA")
    with subprocess.Popen(["zstd", "-dc", archive], stdout=subprocess.PIPE) as proc:
        with tarfile.open(fileobj=proc.stdout, mode="r|") as tar:
            for member in tar:
                name = PurePosixPath(member.name)
                if not name.is_relative_to(prefix) or not member.isfile():
                    continue
                key = str(name.relative_to(prefix))
                if key not in keys:
                    continue
                if key in found:
                    raise ValueError(f"duplicate archive entry {key}")
                found.add(key)
                dst = dest / key
                dst.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as src, dst.open("wb") as out:
                    shutil.copyfileobj(src, out)
        # tarfile stops at the tar end marker; let zstd flush its final padding.
        while proc.stdout.read(65536):
            pass
        if proc.wait():
            raise ValueError("zstd decompression failed")
    if found != keys:
        raise ValueError(f"{len(keys - found)} competition files missing from the archive")


def timed_features(path):
    start = time.perf_counter()
    try:
        values, checksum = extract(path)
    except Exception as exc:
        raise ValueError(f"{path}: {exc}") from exc
    return values, checksum, time.perf_counter() - start


def prepare(cache, output, workers, year=2025):
    if workers < 1:
        raise ValueError("workers must be positive")
    cache.mkdir(parents=True, exist_ok=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    url, sha, solvers, expected = SOURCES[year]
    runs = read_runs(download(cache, url, sha), solvers, expected)
    archive = download(cache, FORMULAS_URL, FORMULAS_SHA)
    root = cache / "QF_NIA"
    unpack_selected(archive, root, set(runs))
    result_cols = [f"{s}_{field}" for s in solvers for field in ("result", "wall_s")]
    fields = ["instance", "family", "formula_sha256", *FEATURES, "feature_s", *result_cols]
    keys = sorted(runs)
    fd, tmp = tempfile.mkstemp(dir=output.parent)
    os.close(fd)
    try:
        with (open(tmp, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz,
              io.TextIOWrapper(gz, encoding="utf-8", newline="") as out,
              ProcessPoolExecutor(workers) as pool):
            writer = csv.DictWriter(out, fields)
            writer.writeheader()
            paths = (root / k for k in keys)
            for n, (key, (features, sha, elapsed)) in enumerate(
                    zip(keys, pool.map(timed_features, paths, chunksize=4)), 1):
                row = dict(instance=key, family=key.split("/")[0], formula_sha256=sha,
                           feature_s=round(elapsed, 6), **features)
                for s, (status, wall) in runs[key].items():
                    row.update({f"{s}_result": status, f"{s}_wall_s": wall})
                writer.writerow(row)
                if n % 1500 == 0:
                    print(f"Extracted {n}/{len(keys)}", flush=True)
        os.replace(tmp, output)
    finally:
        Path(tmp).unlink(missing_ok=True)
    print(f"Wrote {len(keys)} matched instances to {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    parser.add_argument("--year", type=int, choices=SOURCES, default=2025)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    output = args.output or (DATASET if args.year == 2025 else DATASET_2026)
    prepare(args.cache, output, args.workers, args.year)
