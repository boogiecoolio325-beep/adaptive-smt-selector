"""Reproducible, training-only nonlinear integer systems independent of all benchmark files."""

import argparse
import hashlib
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

from smtselect.fastest.local import measure
from smtselect.study.data import read_table, writer
from .rewrite import library, prepare
from .rewrite_data import COLUMNS, DIR, RUN_KEYS


def expr(op, *args):
    return "(" + op + " " + " ".join(args) + ")"


def num(n):
    return str(n) if n >= 0 else expr("-", str(-n))


def summands(terms):
    return terms[0] if len(terms) == 1 else expr("+", *terms)


def bounds(x, lo, hi):
    return [expr("<=", num(lo), x), expr("<=", x, num(hi))]


def generate(kind, seed):
    r = random.Random(f"coverage-augmentation-v1/{kind}/{seed}")
    names = [f"x{i}" for i in range(r.choice([2, 3, 4, 6, 9, 13, 19]))]
    planted = {v: r.randint(-4, 4) for v in names}
    tests = []
    if kind == "certificate":
        width = r.choice([1, 2, 4, 8, 16])
        for x in names[: r.randint(1, len(names))]:
            tests.extend(bounds(x, -width, width))
        terms_per_branch = r.choice([2, 4, 6])
        xs = names.copy()
        for group in range(r.choice([2, 4, 8, 12, 16])):
            branches = []
            for b in range(r.choice([1, 2, 3])):
                ys = [f"m{group}_{b}_{i}" for i in range(terms_per_branch)]
                names.extend(ys)
                clauses = [expr(">=", y, "0") for y in ys]
                clauses.append(expr(">=", summands(ys), "1"))
                for _ in range(r.choice([1, 2, 3, 4])):
                    polys = [expr("*", r.choice(xs), y) for y in r.sample(ys, r.randint(1, len(ys)))]
                    polys.extend(
                        expr("*", num(r.choice([-3, -2, -1, 1, 2, 3])), y)
                        for y in r.sample(ys, r.randint(1, len(ys)))
                    )
                    clauses.append(expr(r.choice(["=", "=", ">="]), summands(polys), num(r.randint(-4, 4))))
                branches.append(expr("and", *clauses))
            tests.append(branches[0] if len(branches) == 1 else expr("or", *branches))
    elif kind == "pell":
        names = names[: r.choice([2, 2, 3, 4])]
        for a, b in zip(names, names[1:]):
            d = r.choice([2, 3, 5, 6, 7, 13, 17, 19, 29, 41, 61, 109])
            target = r.choice([-7, -4, -1, 1, 1, 2, 3, 4, 7, 13])
            tests.append(expr("=", expr("-", expr("*", a, a), expr("*", num(d), b, b)), num(target)))
            tests.append(expr(">", b, num(r.choice([0, 1, 10, 100, 2000]))))
        if r.random() < 0.4:
            tests.append(expr("<", names[0], num(r.choice([40, 4000, 1000000]))))
    elif kind == "residues":
        for _ in range(r.randint(2, 3 * len(names))):
            a, b = r.sample(names, 2)
            mod = r.choice([5, 7, 11, 13, 17, 23, 31, 63, 97, 127, 257, 1009])
            offset = r.randint(-9, 9)
            target = (planted[a] * (planted[b] + offset)) % mod
            tests.append(
                expr(
                    "=",
                    expr("mod", expr("*", a, expr("+", b, num(offset))), num(mod)),
                    num(target if r.random() < 0.85 else r.randrange(mod)),
                )
            )
        if r.random() < 0.5:
            for x in names:
                tests.extend(bounds(x, -12, 12))
    else:
        if r.random() < 0.65:
            for v in names[: r.randint(1, len(names))]:
                tests.extend(bounds(v, -8, 8))
        for _ in range(r.randint(2, 3 * len(names))):
            branches = []
            for _ in range(1 if kind == "sparse" else r.randint(2, 4)):
                terms = []
                target = 0
                for _ in range(r.randint(1, 7)):
                    c = r.choice([-7, -3, -2, -1, 1, 2, 3, 7, 31])
                    vs = r.choices(names, k=r.choice([1, 2, 2, 2, 3]))
                    p = c
                    for v in vs:
                        p *= planted[v]
                    target += p
                    terms.append(expr("*", num(c), *vs))
                if r.random() < 0.2:
                    target += r.choice([-3, -1, 1, 3])
                branches.append(expr(r.choice(["=", "<=", ">="]), summands(terms), num(target)))
            tests.append(branches[0] if kind == "sparse" else expr("or", *branches))
    return (
        "\n".join(
            [
                "(set-logic QF_NIA)",
                *(f"(declare-const {v} Int)" for v in names),
                *(f"(assert {t})" for t in tests),
                "(check-sat)",
                "",
            ]
        )
    ).encode()


def make_row(task):
    kind, seed, cache = task
    key = f"generated-{kind}/{seed:04d}.smt2"
    raw = generate(kind, seed)
    start = perf_counter()
    reduced, z, sha = prepare(raw)
    elapsed = perf_counter() - start
    path = cache / "generated" / key
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(reduced)
    return dict(
        instance=key,
        family="generated-" + kind,
        formula_sha256=sha,
        reduced_sha256=hashlib.sha256(reduced).hexdigest(),
        feature_s=elapsed,
        **dict(zip(COLUMNS, z)),
    )


def run(cache, bins, workers):
    library()
    tasks = [
        (kind, j, cache)
        for j in range(160)
        for kind in ("certificate", "pell", "residues", "sparse", "branch")
    ]
    with ProcessPoolExecutor(min(24, workers)) as pool:
        allrows = list(pool.map(make_row, tasks, chunksize=4))
    seen = set()
    rows = []
    for r in allrows:
        if r["reduced_sha256"] not in seen:
            rows.append(r)
            seen.add(r["reduced_sha256"])
    with writer(DIR / "augmented_features.csv.gz", list(rows[0])) as out:
        out.writerows(rows)
    print("Generated", len(tasks), "unique", len(rows), flush=True)
    keys = [r["instance"] for r in rows]
    allruns = []
    for start in range(0, len(keys), 192):
        batch = keys[start : start + 192]
        tag = hashlib.sha256("\n".join(batch).encode()).hexdigest()[:16]
        f = cache / "trials" / f"generated-{tag}.csv.gz"
        if not f.exists() or not f.with_name(f.name.split(".")[0] + "_machine.json").exists():
            measure(batch, cache / "generated", f, bins, workers)
        allruns.extend(read_table(f))
        print("Measured", start + len(batch), "/", len(keys), flush=True)
    with writer(DIR / "augmented_runs.csv.gz", RUN_KEYS) as out:
        out.writerows(allruns)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--bins", nargs=3, required=True)
    p.add_argument("--workers", type=int, default=48)
    a = p.parse_args()
    run(a.cache, a.bins, a.workers)
