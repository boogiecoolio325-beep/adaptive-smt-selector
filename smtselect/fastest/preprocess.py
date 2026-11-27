"""One solver-independent formula transformation shared by fitting, measurement and live selection."""

import hashlib
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import z3

from smtselect.features import FEATURES, extract_bytes, formula_input

NORMAL_NAMES = tuple("normal_" + name for name in FEATURES)
FEATURE_COLUMNS = (*FEATURES, *NORMAL_NAMES)


def normalize(raw):
    formula, _ = formula_input(raw)
    # A fresh context makes Z3 term numbering independent of the previous input.
    ctx = z3.Context()
    parsed = z3.parse_smt2_string(b"(set-logic QF_NIA)\n" + formula, ctx=ctx)
    output = z3.Solver(ctx=ctx)
    seen = set()
    for root in parsed:
        simplified = z3.simplify(root, arith_lhs=True, sort_sums=True, flat=True, som=False)
        stack = [simplified]
        while stack:
            term = stack.pop()
            ident = term.get_id()
            if ident in seen or z3.is_true(term):
                continue
            if z3.is_false(term):
                return b"(set-logic QF_NIA)\n(assert false)\n(check-sat)\n"
            if z3.is_and(term):
                stack.extend(reversed(term.children()))
                continue
            # Kept assertions remain alive in output, so their ids cannot be recycled.
            seen.add(ident)
            output.add(term)
    return b"(set-logic QF_NIA)\n" + output.sexpr().encode() + b"\n(check-sat)\n"


@dataclass
class Prepared:
    normalized: bytes
    values: dict
    raw_sha: str
    normalized_sha: str
    elapsed: float


def prepare(path):
    start = perf_counter()
    raw = Path(path).read_bytes()
    raw_values, raw_sha = extract_bytes(raw)
    normalized = normalize(raw)
    after, _ = extract_bytes(normalized)
    values = {**raw_values, **{"normal_" + k: v for k, v in after.items()}}
    return Prepared(
        normalized, values, raw_sha, hashlib.sha256(normalized).hexdigest(), perf_counter() - start
    )
