import itertools
import json
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np

from smtselect.__main__ import read_fixed_plan
from smtselect.data import digest
from smtselect.study.audit import audit
from smtselect.study.data import ROOT, SOURCES, read_table
from smtselect.study.policy_tree import RegretTree
from smtselect.study.replay import replay
from smtselect.study.train import LOCKED_FILES, matrix, runtimes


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

    def test_deployed_predictions_and_published_counts(self):
        for source, (limit, solvers) in SOURCES.items():
            d = ROOT / source
            model = joblib.load(d / "model.joblib")
            features = read_table(d / "test_features.csv.gz")
            frozen = read_table(d / "test_predictions.csv.gz")
            runs = read_table(d / "test_labels.csv.gz")
            manifest = [r["instance"] for r in features]
            self.assertEqual(manifest, [r["instance"] for r in runs])
            self.assertEqual(manifest, [r["instance"] for r in frozen])
            x = matrix(features)
            np.testing.assert_array_equal(model["model"].costs(x).argmin(axis=1),
                                          [solvers.index(r["choice"]) for r in frozen])
            np.testing.assert_array_equal(model["schedule_model"].choose(x), [int(r["joint_action"]) for r in frozen])
            if source == "comp24":
                plans = model["schedule_model"].plans
                for row, prediction in zip(features, frozen):
                    expected = ((0, ((1, 3.), (2, 3.))) if int(row["products"]) <= 91
                                else (1, ((2, 12.), (0, 48.))))
                    self.assertEqual(plans[int(prediction["joint_action"])], expected)
            wall, valid = runtimes(runs, solvers)
            good = valid & (wall <= limit)
            stats = json.loads((d / "results.json").read_text())
            self.assertEqual(stats["union"], int(good.any(axis=1).sum()))
            self.assertEqual(stats["labels_sha256"], digest(d / "test_labels.csv.gz"))
            for j, s in enumerate(solvers):
                self.assertEqual(stats["metrics"][s]["solved"], int(good[:,j].sum()))
            solved = []
            par = []
            for i, r in enumerate(frozen):
                t = float(features[i]["feature_s"]) + float(r["inference_s"])
                main = solvers.index(r["choice"])
                if model["use_joint"]:
                    main, prefix = model["schedule_model"].plans[int(r["joint_action"])]
                    t += float(r["joint_inference_s"])
                else:
                    prefix = model["prefix"]
                stages = [(s, cap) for s, cap in prefix if s != main] + [(main, limit)]
                ok = False
                for s, cap in stages:
                    if t >= limit:
                        break
                    available = min(limit - t, cap)
                    ok = valid[i,s] and wall[i,s] <= available
                    t += min(available, wall[i,s])
                    if ok:
                        break
                solved.append(ok)
                par.append(t if ok else 2 * limit)
            self.assertEqual(stats["metrics"]["adaptive_schedule"]["solved"], sum(solved))
            self.assertAlmostEqual(stats["metrics"]["adaptive_schedule"]["mean_par2_s"], np.mean(par))

    def test_fixed_control_cli_and_deadline(self):
        for source in SOURCES:
            d = ROOT / source
            plan = read_fixed_plan(d / "fixed_plan.json")
            self.assertEqual([s["max_wall_s"] for s in plan["stages"]], [3., 12., "remaining"])
            self.assertEqual(plan["total_budget_s"], SOURCES[source][0])
        with tempfile.TemporaryDirectory() as tmp:
            invalid = Path(tmp) / "invalid.json"
            invalid.write_text('{"total_budget_s":300,"stages":[{"solver":"z3","max_wall_s":12}]}')
            with self.assertRaises(ValueError):
                read_fixed_plan(invalid)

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
