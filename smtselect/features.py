"""Extract structural features without calling a solver or using benchmark metadata."""

import hashlib
import math
import re
from dataclasses import dataclass
from pathlib import Path

import z3
from z3 import z3core as api

GROUPS = {
    "size": ("formula_bytes", "declarations", "assertions"),
    "boolean": ("and_nodes", "or_nodes", "not_nodes", "implications", "ite_nodes"),
    "arithmetic": ("equalities", "distinct_nodes", "inequalities", "additions",
                   "subtractions", "products", "div_mod_nodes"),
    "nonlinear": ("max_poly_degree", "nonlinear_products", "nonlinear_product_fraction",
                  "max_product_arity", "power_nodes"),
    "variables": ("active_vars", "int_vars", "bool_vars", "mean_var_uses",
                  "max_var_uses", "cooccurring_var_pairs"),
    "structure": ("dag_nodes", "dag_edges", "max_depth", "mean_depth",
                  "max_arity", "shared_node_fraction"),
    "numeric": ("numerals", "mean_log_abs_numeral", "max_log_abs_numeral",
                "unit_numeral_fraction", "coefficient_factors", "mean_log_abs_coefficient"),
}
FEATURES = tuple(name for group in GROUPS.values() for name in group)
POLY_CAP = 1024

# Strings and quoted symbols can contain parentheses, semicolons, or entire commands.
_LITERAL = rb'"(?:[^"]|"")*"|\|[^|]*\|'
_COMMENTS = re.compile(_LITERAL + rb"|;[^\r\n]*")
_DELIMITERS = re.compile(_LITERAL + rb"|[()]")
_HEAD = re.compile(rb"\(\s*([^()\s]+)")
_FORMULA = {b"assert", b"declare-const", b"declare-fun", b"define-fun", b"define-const",
            b"define-sort"}
_IGNORED = {b"set-info", b"set-option", b"get-info", b"get-model", b"get-value",
            b"get-option", b"get-assertions", b"get-assignment", b"echo"}

_ENGINE_OPTION = re.compile(rb"\(\s*set-option\s+:(use-portfolio|tactic\.default_tactic|parallel\.enable|smt\.threads)\s+([^)]*)", re.I)


def formula_input(raw):
    """Keep declarations, definitions, and assertions from one QF_NIA query."""
    raw = _COMMENTS.sub(lambda m: b" " if m[0].startswith(b";") else m[0], raw)
    depth = end = declarations = queries = 0
    commands = []
    logic = exited = False
    for m in _DELIMITERS.finditer(raw):
        if m[0] == b"(":
            if depth == 0:
                start = m.start()
                if exited or raw[end:start].strip():
                    raise ValueError("unexpected text or command outside the query")
            depth += 1
        elif m[0] == b")":
            depth -= 1
            if depth < 0:
                raise ValueError("unbalanced closing parenthesis")
            if depth:
                continue
            end = m.end()
            cmd = raw[start:end]
            head_match = _HEAD.match(cmd)
            if not head_match:
                raise ValueError("empty SMT-LIB command")
            head = head_match[1]
            if head in _FORMULA:
                if queries:
                    raise ValueError("formula changes after check-sat")
                commands.append(cmd)
                declarations += head.startswith(b"declare-")
            elif head == b"set-logic":
                if logic or not re.fullmatch(rb"\(\s*set-logic\s+QF_NIA\s*\)", cmd):
                    raise ValueError("expected one (set-logic QF_NIA)")
                logic = True
            elif head == b"set-option":
                option = _ENGINE_OPTION.match(cmd)
                if option and option[2].strip().lower() not in (
                    (b"1",) if option[1].lower() == b"smt.threads" else (b"false",)
                ):
                    raise ValueError("the input overrides the selected single-engine configuration")
            elif head == b"check-sat":
                queries += 1
                if queries > 1 or not re.fullmatch(rb"\(\s*check-sat\s*\)", cmd):
                    raise ValueError("expected a single check-sat query")
            elif head == b"exit":
                exited = True
            elif head not in _IGNORED:
                raise ValueError(f"unsupported single-query command {head!r}")
    if depth or raw[end:].strip() or not logic:
        raise ValueError("incomplete SMT-LIB input or missing (set-logic QF_NIA)")
    return b"\n".join(commands), declarations


_COUNT_KINDS = {
    z3.Z3_OP_AND: "and_nodes", z3.Z3_OP_OR: "or_nodes", z3.Z3_OP_NOT: "not_nodes",
    z3.Z3_OP_IMPLIES: "implications", z3.Z3_OP_ITE: "ite_nodes", z3.Z3_OP_EQ: "equalities",
    z3.Z3_OP_DISTINCT: "distinct_nodes", z3.Z3_OP_ADD: "additions", z3.Z3_OP_MUL: "products",
    z3.Z3_OP_POWER: "power_nodes",
}
_SUB = {z3.Z3_OP_SUB, z3.Z3_OP_UMINUS}
_DIV = {z3.Z3_OP_DIV, z3.Z3_OP_IDIV, z3.Z3_OP_MOD, z3.Z3_OP_REM}
_CMP = {z3.Z3_OP_LE, z3.Z3_OP_LT, z3.Z3_OP_GE, z3.Z3_OP_GT}
_COUNT_KINDS.update(dict.fromkeys(_CMP, "inequalities"))
_COUNT_KINDS.update(dict.fromkeys(_DIV, "div_mod_nodes"))
_COUNT_KINDS.update(dict.fromkeys(_SUB, "subtractions"))

@dataclass(slots=True)
class Term:
    children: list
    degree: int | None = None  # None outside the recognized polynomial fragment
    dependent: bool = False
    variable: bool = False
    log_literal: float | None = None
    exponent: int | None = None

def literal_stats(text):
    """SMT-LIB integer numerals can exceed the float and Python int conversion limits."""
    digits = text.lstrip("-")
    if not digits.isdigit():
        raise ValueError(f"expected an integer numeral, got {text[:40]!r}")
    if len(digits) > 15:
        log_abs = math.log(int(digits[:15])) + (len(digits) - 15) * math.log(10)
    else:
        log_abs = math.log1p(int(digits))
    exponent = None if text.startswith("-") else min(int(digits[:5]), POLY_CAP)
    return log_abs, exponent

def extract(path):
    return extract_bytes(Path(path).read_bytes())


def extract_bytes(raw):
    formula, declarations = formula_input(raw)
    f = dict.fromkeys(FEATURES, 0)
    f.update(formula_bytes=len(formula), declarations=declarations)
    # Keep the vector alive while using borrowed Z3 AST handles below.
    roots = z3.parse_smt2_string(b"(set-logic QF_NIA)\n" + formula)
    ctx = roots.ctx.ref()
    root_handles = [api.Z3_ast_vector_get(ctx, roots.vector, i) for i in range(len(roots))]
    f["assertions"] = len(root_handles)
    index = {}
    terms = []
    stack = [(a, None) for a in root_handles]
    while stack:
        a, frame = stack.pop()
        if a.value in index:
            continue
        if frame is None:
            ast_kind = api.Z3_get_ast_kind(ctx, a)
            if ast_kind not in (z3.Z3_APP_AST, z3.Z3_NUMERAL_AST):
                raise ValueError("expected a quantifier-free arithmetic expression")
            kind = api.Z3_get_decl_kind(ctx, api.Z3_get_app_decl(ctx, a))
            children = [api.Z3_get_app_arg(ctx, a, j) for j in range(api.Z3_get_app_num_args(ctx, a))]
            if any(c.value not in index for c in children):
                stack.append((a, (kind, children)))
                stack.extend((c, None) for c in children if c.value not in index)
                continue
        else:
            kind, children = frame
        child_ids = [index[c.value] for c in children]
        args = [terms[i] for i in child_ids]
        term = Term(child_ids, dependent=any(c.dependent for c in args))
        arity = len(args)
        f["max_arity"] = max(f["max_arity"], arity)
        f["dag_edges"] += arity
        if kind in _COUNT_KINDS:
            f[_COUNT_KINDS[kind]] += 1
        if kind == z3.Z3_OP_UNINTERPRETED:
            sort = api.Z3_get_sort_kind(ctx, api.Z3_get_sort(ctx, a))
            if arity or sort not in (z3.Z3_INT_SORT, z3.Z3_BOOL_SORT):
                raise ValueError("expected only free Int or Bool variables")
            is_int = sort == z3.Z3_INT_SORT
            f["int_vars" if is_int else "bool_vars"] += 1
            term.variable = term.dependent = True
            term.degree = 1 if is_int else None
        elif kind == z3.Z3_OP_ANUM:
            text = api.Z3_get_numeral_string(ctx, a)
            term.log_literal, term.exponent = literal_stats(text)
            term.degree = 0
            f["numerals"] += 1
            f["mean_log_abs_numeral"] += term.log_literal
            f["max_log_abs_numeral"] = max(f["max_log_abs_numeral"], term.log_literal)
            f["unit_numeral_fraction"] += text in ("1", "-1")
        elif kind in _SUB or kind == z3.Z3_OP_ADD:
            if all(c.degree is not None for c in args):
                term.degree = max(c.degree for c in args)
            if kind == z3.Z3_OP_UMINUS:
                term.log_literal = args[0].log_literal
        elif kind == z3.Z3_OP_MUL:
            f["max_product_arity"] = max(f["max_product_arity"], arity)
            f["nonlinear_products"] += sum(c.dependent for c in args) >= 2
            if all(c.degree is not None for c in args):
                term.degree = min(sum(c.degree for c in args), POLY_CAP)
            for c in args:
                if c.log_literal is not None:
                    f["coefficient_factors"] += 1
                    f["mean_log_abs_coefficient"] += c.log_literal
        elif kind == z3.Z3_OP_POWER and arity == 2:
            base, exp = args
            if base.degree is not None and exp.exponent is not None:
                term.degree = min(base.degree * exp.exponent, POLY_CAP)
        elif kind == z3.Z3_OP_TO_REAL:
            term.degree = args[0].degree
            term.log_literal = args[0].log_literal
            term.exponent = args[0].exponent
        f["max_poly_degree"] = max(f["max_poly_degree"], term.degree or 0)
        if arity >= 2:
            n = len({i for i in child_ids if terms[i].variable})
            f["cooccurring_var_pairs"] += n * (n - 1) // 2
        index[a.value] = len(terms)
        terms.append(term)

    # Postorder indices ensure that all parents precede a child in the reverse pass.
    depth = [0] * len(terms)
    uses = [0] * len(terms)
    for a in root_handles:
        uses[index[a.value]] += 1
    for i in reversed(range(len(terms))):
        for j in terms[i].children:
            depth[j] = max(depth[j], depth[i] + 1)
            uses[j] += 1
    variable_uses = [u for t, u in zip(terms, uses) if t.variable]
    f["dag_nodes"] = len(terms)
    f["active_vars"] = len(variable_uses)
    f["max_var_uses"] = max(variable_uses, default=0)
    f["mean_var_uses"] = sum(variable_uses) / max(1, len(variable_uses))
    f["max_depth"] = max(depth, default=0)
    f["mean_depth"] = sum(depth) / max(1, len(terms))
    f["shared_node_fraction"] = sum(u > 1 for u in uses) / max(1, len(terms))
    f["nonlinear_product_fraction"] = f["nonlinear_products"] / max(1, f["products"])
    f["mean_log_abs_coefficient"] /= max(1, f["coefficient_factors"])
    f["mean_log_abs_numeral"] /= max(1, f["numerals"])
    f["unit_numeral_fraction"] /= max(1, f["numerals"])
    return f, hashlib.sha256(formula).hexdigest()
