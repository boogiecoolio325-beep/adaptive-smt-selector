import tempfile
import unittest
from pathlib import Path

import numpy as np

from smtselect.data import LIMIT
from smtselect.features import FEATURES, extract, formula_input
from smtselect.metrics import classification, observed_cost, replay


class FormulaTests(unittest.TestCase):
    def test_metadata_independence_and_shared_terms(self):
        forms = """
(declare-const |x;()| Int)
(declare-const y Int)
(assert (let ((t (* |x;()| y))) (= (* t t) (+ t 9))))
(check-sat)
"""
        with tempfile.TemporaryDirectory() as folder:
            first, second = Path(folder) / "a.smt2", Path(folder) / "b.smt2"
            first.write_text("(set-logic QF_NIA)\n(set-info :status sat)\n" + forms)
            second.write_text('(set-info :source |);(check-sat)|)\n(set-logic QF_NIA)\n'
                              '(set-info :status unknown) ; trailing metadata\n' + forms)
            a, h = extract(first)
            self.assertEqual((a, h), extract(second))
            self.assertEqual(set(a), set(FEATURES))
            self.assertEqual((a["int_vars"], a["assertions"], a["max_poly_degree"]), (2, 1, 4))
            self.assertEqual((a["products"], a["nonlinear_products"]), (2, 2))
            self.assertGreater(a["shared_node_fraction"], 0)
            self.assertEqual(a["cooccurring_var_pairs"], 1)

    def test_reject_unrelated_queries(self):
        for raw in [b"(set-logic QF_BV)", b"(set-logic QF_NIA)(push 1)",
                    b"(set-logic QF_NIA)(check-sat)(check-sat)",
                    b"(set-logic QF_NIA)(check-sat)(assert true)"]:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                formula_input(raw)


class ReplayTests(unittest.TestCase):
    def test_one_shared_deadline_and_early_release(self):
        wall = np.array([[1, 1199.5], [0.5, 1199.0], [9, 1199], [5, 8]], dtype=float)
        ans = np.array([[False, True], [False, True], [True, True], [True, False]])
        plan = replay(wall, ans, np.array([1, 1, 1, 0]), overhead=0.25, probe=(0, 5))
        np.testing.assert_array_equal(plan.solved, [False, True, False, True])
        np.testing.assert_allclose(plan.par2, [2 * LIMIT, 1199.75, 2 * LIMIT, 5.25])
        np.testing.assert_allclose(plan.wall, [LIMIT, 1199.75, LIMIT, 5.25])

    def test_first_answer_and_timeout_labels(self):
        wall = np.array([[1, 1199, 2], [1, 2, 0.1], [3, 3, 4], [1200, 1201, 1202]])
        ans = np.array([[True, True, True], [False, False, False], [True, True, True], [True, True, True]])
        choices = np.array([1, 2, 0, 0])
        base = observed_cost(wall, ans)
        self.assertEqual(classification(base, choices)["unique_winner_instances"], 2)
        self.assertEqual(classification(base, choices)["accuracy"], 0.5)
        run = replay(wall, ans, choices, overhead=0.5, probe=(0, 5))
        np.testing.assert_allclose(run.par2, [1.5, 2400, 3.5, 2400])


if __name__ == "__main__":
    unittest.main()
