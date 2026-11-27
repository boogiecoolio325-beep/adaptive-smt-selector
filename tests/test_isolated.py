import itertools
import json
import unittest

import numpy as np

from smtselect.data import digest
from smtselect.study.audit import audit
from smtselect.study.data import ROOT, SOURCES, read_table
from smtselect.study.policy_tree import RegretTree
from smtselect.study.replay import replay
from smtselect.study.train import LOCKED_FILES


class FamilyIsolation(unittest.TestCase):
    def test_global_manifests_and_folds(self):
        report = audit()
        self.assertEqual(set(report["cross_partition_overlaps"].values()), {0})
        self.assertEqual(report["distinct_test_paths"], 8542)

    def test_frozen_inputs(self):
        for source in SOURCES:
            d = ROOT / source
            lock = json.loads((d / "freeze.json").read_text())
            self.assertEqual(set(lock), set(LOCKED_FILES))
            self.assertEqual(lock, {f: digest(d / f) for f in LOCKED_FILES})

    def test_policy_tree_reduces_action_cost(self):
        x = np.arange(100.)[:, None]
        y = np.column_stack((x[:, 0] >= 50, x[:, 0] < 50)).astype(float)
        model = RegretTree(1, 8).fit(x, y, np.ones(len(x)))
        np.testing.assert_array_equal(model.predict(x).argmin(axis=1), y.argmin(axis=1))

    def test_shared_budget_matches_independent_per_row_clock(self):
        # Includes an early unknown, an answer exactly on a cap, and exhausted feature time.
        wall = np.array([[1., 2., 8.], [7., 4., 0.], [4., 3., 6.], [2., 5., 2.]])
        answers = np.array([[False, True, True], [True, False, True],
                            [True, True, True], [True, True, False]])
        overhead = np.array([.5, 10., 2., 4.])
        for main in itertools.product(range(3), repeat=len(wall)):
            prefix = [(0, 2.), (1, 3.)]
            solved, elapsed, par = replay(wall, answers, list(main), overhead, 10., prefix)
            for i, final in enumerate(main):
                t, ok = overhead[i], False
                stages = [(s, c) for s, c in prefix if s != final] + [(final, 10.)]
                for s, cap in stages:
                    if t >= 10.:
                        break
                    available = min(10. - t, cap)
                    ok = bool(answers[i,s] and wall[i,s] <= available)
                    t += min(wall[i,s], available)
                    if ok:
                        break
                self.assertEqual((solved[i], elapsed[i], par[i]), (ok, t, t if ok else 20.))


if __name__ == "__main__":
    unittest.main()
