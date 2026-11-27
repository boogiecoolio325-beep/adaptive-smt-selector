"""Value propagation, equality substitution and bounded polynomial expansion; no search."""

from pathlib import Path

import numpy as np
import z3

from smtselect.features import formula_input
from .features import surface_formula
from .rewrite import prepare as bounded


def engine():
    # A fresh context also resets the term ordering and any generated auxiliary names.
    ctx = z3.Context()
    tactic = z3.Then(
        z3.With(z3.Tactic("propagate-values", ctx=ctx), max_steps=12000),
        z3.With(z3.Tactic("solve-eqs", ctx=ctx), solve_eqs_max_occs=12),
        z3.With(
            z3.Tactic("simplify", ctx=ctx),
            arith_lhs=True,
            sort_sums=True,
            flat=True,
            som=True,
            som_blowup=2,
            max_steps=12000,
        ),
        ctx=ctx,
    )
    return ctx, tactic


def eliminate(raw):
    clean, _ = formula_input(raw)
    original = b"(set-logic QF_NIA)\n" + clean + b"\n(check-sat)\n"
    if len(clean) > 65536:
        return original
    ctx, tactic = engine()
    roots = z3.parse_smt2_string(b"(set-logic QF_NIA)\n" + clean, ctx=ctx)
    goal = z3.Goal(ctx=ctx)
    goal.add(*roots)
    try:
        result = tactic(goal)
    except z3.Z3Exception as exc:
        if "step" not in str(exc).lower():
            raise
        return original
    if len(result) != 1 or result[0].precision() != z3.Z3_GOAL_PRECISE:
        raise ValueError("exact, single formula expected from algebraic preprocessing")
    # Solver objects here only serialize assertions and declarations. There is no check().
    printer = z3.Solver(ctx=ctx)
    printer.add(*result[0])
    output = b"(set-logic QF_NIA)\n" + printer.sexpr().encode() + b"\n(check-sat)\n"
    return original if len(output) > max(40000, 6 * len(clean)) else output


def prepare(raw):
    _, base, sha = bounded(raw)
    reduced = eliminate(raw)
    clean, _ = formula_input(reduced)
    lexical, _ = surface_formula(clean)
    return reduced, np.r_[base, lexical], sha


if __name__ == "__main__":
    import sys

    sys.stdout.buffer.write(eliminate(Path(sys.argv[1]).read_bytes()))
