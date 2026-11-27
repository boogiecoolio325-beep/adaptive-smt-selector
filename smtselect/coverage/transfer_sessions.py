"""Prepare authentic single-query states from the pinned Elster incremental submission."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from urllib.parse import quote

import numpy as np

from smtselect.fastest.local import PREFIX, REPO, REV, commands, get, query_snapshots
from smtselect.study.data import writer
from .matched import ordered_key
from .single_features import ID_FIELDS, NAMES, record
from .transfer_data import DIR, HOSTS, SESSIONS, register


def positions(session, total):
    n = total - 1
    parts = min(8, max(0, n))
    return {
        min(range(2 + j * n // parts, 2 + (j + 1) * n // parts),
            key=lambda i: ordered_key(f"{session}/{i}", "transfer-v1/session"))
        for j in range(parts)
    }


def one(task):
    entry, cache, root = task
    upstream = entry["path"]
    session = upstream.removeprefix("incremental/QF_NIA/")
    src = cache / session
    if not src.exists():
        src.parent.mkdir(parents=True, exist_ok=True)
        src.write_bytes(get(f"https://raw.githubusercontent.com/{REPO}/{REV}/{quote(upstream)}"))
    raw = src.read_bytes()
    blob = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
    if blob != entry["sha"]:
        raise ValueError(f"unexpected session data {session}")
    total = sum(head == b"check-sat" for head, _ in commands(raw))
    chosen = positions(session, total)
    contents = []
    for index, snapshot in query_snapshots(raw, chosen):
        k = f"{session.removesuffix('.smt2')}/q{index:06d}.smt2"
        target = root / k
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(snapshot)
        row, counts = record((k, target))
        contents.append((index, row, counts))
    if {index for index, _, _ in contents} != chosen:
        raise ValueError(f"incomplete snapshots for {session}")
    return session, blob, total, contents


def prepare(cache, shared, tree, workers):
    if tree:
        upstream = json.loads(tree.read_text())
    else:
        upstream = json.loads(get(f"https://api.github.com/repos/{REPO}/git/trees/{REV}?recursive=1"))
    if upstream["truncated"] or upstream["sha"] != REV:
        raise ValueError("wrong or partial source revision")
    files = [e for e in upstream["tree"] if e["path"].startswith(PREFIX) and e["path"].endswith(".smt2")]
    if len(files) != 181:
        raise ValueError("incomplete upstream collection")
    manifest, features, indices = [], [], []
    tasks = [(e, cache, shared / "formulas") for e in sorted(files, key=lambda entry: entry["path"])]
    with ProcessPoolExecutor(workers) as pool:
        for i, (session, sha, n, rows) in enumerate(pool.map(one, tasks), 1):
            for index, row, counts in rows:
                features.append((row, counts))
                indices.append(dict(instance=row["instance"], session=session, git_blob=sha, query=index, total_queries=n))
                manifest.append({**{k: row[k] for k in ID_FIELDS}, "program": session, "cohort": "new_session"})
            if i % 20 == 0:
                print(i, "sessions", len(manifest), "queries", flush=True)
    features.sort(key=lambda item: item[0]["instance"])
    with writer(DIR / "sessions_features.csv.gz", [*ID_FIELDS, "feature_s", *NAMES]) as out:
        out.writerows(r for r, _ in features)
    np.savez_compressed(DIR / "sessions_features.npz", counts=np.stack([v for _, v in features]))
    with writer(DIR / "session_queries.csv.gz", list(indices[0])) as out:
        out.writerows(sorted(indices, key=lambda r: r["instance"]))
    register(SESSIONS, manifest, HOSTS)
    print(len(manifest), "independent queries prepared", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--shared", type=Path, required=True)
    p.add_argument("--tree", type=Path)
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    prepare(a.raw, a.shared, a.tree, a.workers)
