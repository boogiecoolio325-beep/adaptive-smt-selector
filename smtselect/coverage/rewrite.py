"""Apply exact finite-range integer product rewriting and collect prediction features."""

import argparse
import ctypes
import hashlib
import os
import platform
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import z3

from smtselect.features import formula_input
from .features import surface_formula

NAMES = (
    "dag_terms",
    "finite_int_vars",
    "small_int_vars",
    "nonlinear_products",
    "linearized_products",
    "expanded_integer_cases",
    "disjunctions",
    "conditional_terms",
    "div_mod_terms",
    "int_vars",
)


@lru_cache(maxsize=2)
def compiled_library(source):
    zdir = Path(z3.__file__).parent
    key = hashlib.sha256(
        source.read_bytes() + z3.get_version_string().encode() + platform.machine().encode()
    ).hexdigest()[:20]
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "adaptive-smt-selector"
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"{source.stem}-{key}.so"
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            out = Path(tmp) / "rewrite.so"
            subprocess.run(
                [
                    "c++",
                    "-O2",
                    "-std=c++17",
                    "-shared",
                    "-fPIC",
                    str(source),
                    "-I",
                    str(zdir / "include"),
                    "-L",
                    str(zdir / "lib"),
                    f"-Wl,-rpath,{zdir / 'lib'}",
                    "-lz3",
                    "-o",
                    str(out),
                ],
                check=True,
            )
            os.replace(out, path)
    return ctypes.CDLL(str(path))


@lru_cache(maxsize=1)
def library():
    lib = compiled_library(Path(__file__).with_suffix(".cpp"))
    lib.rewrite_formula.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_double)]
    lib.rewrite_formula.restype = ctypes.c_char_p
    lib.rewrite_error.restype = ctypes.c_char_p
    return lib


def prepare(raw):
    # Both passes ignore comments and SMT metadata. No model input includes identifier names.
    clean, _ = formula_input(raw)
    lex, sha = surface_formula(clean)
    native = library()
    stats = (ctypes.c_double * len(NAMES))()
    reduced = native.rewrite_formula(b"(set-logic QF_NIA)\n" + clean, stats)
    if reduced is None:
        raise ValueError(native.rewrite_error().decode())
    return reduced, np.r_[lex, np.array(stats), len(reduced)], sha


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true")
    parser.add_argument("file", type=Path, nargs="?")
    args = parser.parse_args()
    library()
    if args.file:
        import sys

        sys.stdout.buffer.write(prepare(args.file.read_bytes())[0])
