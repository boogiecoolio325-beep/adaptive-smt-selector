import json
import subprocess
import sys
import tempfile
import unittest
from statistics import median
from pathlib import Path

import joblib
import numpy as np
import z3

from smtselect.coverage.data import ROOT, SOURCES
from smtselect.coverage.data import test_outcomes as measurements
from smtselect.coverage.rewrite import prepare
from smtselect.coverage.rewrite_data import COLUMNS, DIR, check_lock
from smtselect.study.data import read_table


class RewriteTests(unittest.TestCase):
    def test_guarded_bounded_products_preserve_formula(self):
        prefix = b"(set-logic QF_NIA)(declare-const x Int)(declare-const y Int)(declare-const b Bool)"
        for assumptions, term, changes in [
            ("(and (<= (- 3) x) (< x 3))", "(= (* x y) 9)", True),
            ("(and (> 4 x) (not (> (- 1) x)))", "(>= (* 2 x y) 9)", True),
            ("(and (<= x (- 2)) (>= x (- 4)))", "(or b (= (* x x y) 5))", True),
            ("(and (<= 0 x) (<= x 3))", "(= (* x y) (* y x))", False),
            ("(or b (and (<= 1 x) (<= x 3)))", "(= (* x y) 9)", False),
            ("(= x 2)", "(= (* x y) 6)", True),
            ("(<= 0 x)", "(= (* x y) 9)", False),
        ]:
            raw = prefix + f"(assert {assumptions})(assert {term})(check-sat)".encode()
            rewritten, features, _ = prepare(raw)
            self.assertEqual(features[-7] > 0, changes)
            valid = z3.Solver()
            valid.add(z3.Xor(z3.And(*z3.parse_smt2_string(raw)), z3.And(*z3.parse_smt2_string(rewritten))))
            self.assertEqual(valid.check(), z3.unsat)


class SingleChoiceCoverage(unittest.TestCase):
    def test_live_execution_rejects_a_schedule(self):
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "smtselect",
                "--plan",
                "--run",
                "examples/commands.json",
                "examples/product.smt2",
            ],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("exactly one solver", result.stderr)

    def test_actual_choices_and_candidate_union(self):
        for source, (limit, names) in SOURCES.items():
            d = ROOT / source
            rows = read_table(d / "predictions.csv.gz")
            ids = [r["instance"] for r in rows]
            wall, answered = measurements(source, ids)
            ref = {
                i for i in range(len(ids)) if any(answered[i, j] and wall[i, j] <= limit for j in range(3))
            }
            solved = set()
            for i, r in enumerate(rows):
                j = names.index(r["solver"])
                self.assertEqual(j, int(r["index"]))
                if (
                    answered[i, j]
                    and wall[i, j] + float(r["preparation_s"]) + float(r["inference_s"]) <= limit
                ):
                    solved.add(i)
            stats = json.loads((d / "results.json").read_text())
            self.assertEqual(stats["selector"]["solved"], len(solved))
            self.assertEqual(stats["selector"]["union"], len(ref))
            self.assertTrue(solved <= ref)
            self.assertEqual(sum(stats["choice_counts"].values()), len(ids))

    def test_cli_starts_one_solver_even_after_unknown(self):
        with tempfile.TemporaryDirectory() as folder:
            d = Path(folder)
            events = d / "events"
            helper = d / "observe.py"
            helper.write_text(
                "import sys,pathlib\nwith pathlib.Path(sys.argv[1]).open('a') as f: f.write(sys.argv[2]+'\\n')\nprint('unknown')\n"
            )
            commands = d / "commands.json"
            commands.write_text(
                json.dumps(
                    {s: [sys.executable, str(helper), str(events), s] for s in ("z3", "cvc5", "yices2")}
                )
            )
            for profile in ("panel", "rewrite"):
                before = len(events.read_text().splitlines()) if events.exists() else 0
                line = subprocess.check_output(
                    [
                        sys.executable,
                        "-m",
                        "smtselect",
                        "--coverage",
                        profile,
                        "--run",
                        str(commands),
                        "examples/product.smt2",
                    ],
                    text=True,
                )
                result = json.loads(line)
                self.assertEqual(result["run"]["answer"], "unknown")
                self.assertEqual(len(result["run"]["attempts"]), 1)
                self.assertEqual(events.read_text().splitlines()[before:], [result["solver"]])

    def test_rewrite_model_matches_every_frozen_decision(self):
        check_lock()
        train, test = (read_table(DIR / f"{s}_features.csv.gz") for s in ("development", "test"))
        for c in (
            "instance",
            "family",
            "formula_sha256",
            "structure_sha256",
            "base_sha256",
            "reduced_sha256",
        ):
            self.assertFalse({r[c] for r in train} & {r[c] for r in test})
        action = joblib.load(DIR / "model.joblib")["action"]
        p = action.predict(np.array([[float(r[c]) for c in COLUMNS] for r in test]))
        self.assertEqual(p.tolist(), [int(r["index"]) for r in read_table(DIR / "predictions.csv.gz")])

    def test_both_reference_unions_from_raw_trials(self):
        from collections import defaultdict

        good = {}
        answers = defaultdict(set)
        for rep in ("base", "reduced"):
            outcomes = defaultdict(list)
            for trial in read_table(DIR / f"test_{rep}_runs.csv.gz"):
                key = trial["instance"], trial["solver"]
                if trial["result"] in ("sat", "unsat"):
                    answers[key[0]].add(trial["result"])
                    t = float(trial["seconds"])
                else:
                    t = float("inf")
                outcomes[key].append(t)
            self.assertTrue(all(len(v) == 3 for v in outcomes.values()))
            good[rep] = {k: median(v) for k, v in outcomes.items()}
        self.assertTrue(all(len(a) <= 1 for a in answers.values()))
        base, rewritten, covered = set(), set(), set()
        for row in read_table(DIR / "predictions.csv.gz"):
            k = row["instance"]
            for rep, ref in (("base", base), ("reduced", rewritten)):
                if min(good[rep][k, s] for s in ("z3", "cvc5", "yices2")) <= 5:
                    ref.add(k)
            t = good[row["representation"]][k, row["solver"]]
            if t + float(row["preparation_s"]) + float(row["inference_s"]) <= 5:
                covered.add(k)
        doc = json.loads((DIR / "results.json").read_text())
        self.assertEqual(
            (doc["primary"]["solved"], doc["primary"]["union"]), (len(covered), len(base | rewritten))
        )
        self.assertEqual(doc["original_union"]["solved"], len(covered & base))
        self.assertEqual(doc["rewritten_union"]["solved"], len(covered & rewritten))
