import json
import unittest
from pathlib import Path

import numpy as np

from smtselect.coverage.single_features import ID_FIELDS, features
from smtselect.coverage.single_score import grade
from smtselect.coverage.single_train import isolated
from smtselect.coverage.standalone import SOLVERS


class SingleEngineTests(unittest.TestCase):
    def test_any_successful_solver_in_literal_union_with_one_shared_deadline(self):
        times = [[2, 4, 12], [20, 20, 9.8], [20, 20, 20], [3, 20, 20]]
        choices = [1, 2, 0, 2]
        pred = [
            dict(instance=f"family/{k}", solver=SOLVERS[s], preparation_s=0.3, inference_s=0.05, cluster=0)
            for k, s in enumerate(choices)
        ]
        runs = [
            dict(instance=row["instance"], solver=s, status="sat" if t < 20 else "timeout", seconds=t)
            for row, ts in zip(pred, times)
            for s, t in zip(SOLVERS, ts)
        ]
        summary, detail = grade(pred, runs, (10.0,))
        score = summary["10"]
        self.assertEqual((score["selector"]["solved"], score["selector"]["union"]), (1, 3))
        self.assertEqual(score["lost_to_overhead"], 1)
        self.assertEqual(score["hindsight_one_solver_per_cluster_ceiling"], 2)
        self.assertEqual(score["gained_over_best_fixed"] - score["lost_to_best_fixed"], -1)
        self.assertEqual([r["in_union"] for r in detail], [1, 1, 0, 1])
        with self.assertRaisesRegex(ValueError, "three independent"):
            grade(pred, runs[:-1], (10.0,))

    def test_held_content_and_programs_excluded_without_dropping_test_rows(self):
        def row(path, ids):
            return dict(zip(ID_FIELDS, (path, *ids)))

        held = [row("20170427-VeryMax/X/a__p1_test.smt2", list("abcd"))]
        same_program = row("20170427-VeryMax/X/a__p2_check.smt2", list("efgh"))
        duplicate_graph = row("new/example.smt2", list("xyzd"))
        unique = row("remaining/a.smt2", list("1234"))
        dev = [same_program, duplicate_graph, unique]
        self.assertEqual(isolated(dev, held, None), [same_program, unique])
        self.assertEqual(isolated(dev, held, "single_cold"), [unique])
        self.assertEqual(len(held), 1)

    def test_preprocessing_has_no_access_to_expected_result_or_benchmark_name(self):
        raw = Path("examples/product.smt2").read_bytes()
        x, g, sha = features(raw)
        annotated = raw.replace(
            b"(set-logic QF_NIA)", b"(set-logic QF_NIA)\n(set-info :status unsat)\n; other/family.smt2"
        )
        x2, g2, sha2 = features(annotated)
        np.testing.assert_equal(x, x2)
        np.testing.assert_equal(g, g2)
        self.assertEqual(sha, sha2)

    def test_example_commands_use_the_registered_engine_settings(self):
        configs = json.loads(Path("examples/commands.json").read_text())
        official = json.loads(Path("studies/coverage/standalone/commands.json").read_text())
        for solver in SOLVERS:
            self.assertEqual(configs[solver][1:], official["solvers"][solver]["options"])
        self.assertIn("--no-use-portfolio", configs["cvc5"])
        self.assertTrue(configs["z3"][-1].endswith("simplify smt)"))
