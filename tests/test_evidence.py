"""Recompute published choices and scores from the shipped artifacts and run records."""

import csv
import json
import unittest
from pathlib import Path

import joblib
import numpy as np

from smtselect.data import DATASET, DATASET_2026, LIMIT, SOLVERS, SOLVERS_2026, digest
from smtselect.experiment import load_data, split
from smtselect.external import novel_instances

ROOT = Path(__file__).resolve().parents[1]


def csv_rows(path):
    with path.open(newline="") as src:
        return list(csv.DictReader(src))


class EvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous = load_data(ROOT / DATASET)
        cls.current = load_data(ROOT / DATASET_2026, SOLVERS_2026)
        cls.train, cls.held = split(cls.previous)

    def verify(self, data, indices, directory, model_path, solvers):
        directory = ROOT / directory
        protocol = json.loads((directory / "protocol.json").read_text())
        self.assertEqual(protocol["model_sha256"], digest(ROOT / model_path))
        bundle = joblib.load(ROOT / model_path)
        self.assertEqual(tuple(bundle["solvers"]), solvers)
        rows = csv_rows(directory / "test_predictions.csv")
        self.assertEqual([r["instance"] for r in rows], data.ids[indices].tolist())
        choices = bundle["model"].costs(data.x[indices]).argmin(axis=1)
        scores = {r["policy"]: r for r in csv_rows(directory / "performance.csv")}
        for j, solver in enumerate(solvers):
            wall = data.wall[indices, j]
            ok = data.answered[indices, j] & (wall <= LIMIT)
            self.assertEqual(int(scores[solver]["solved"]), int(ok.sum()))
            self.assertAlmostEqual(float(scores[solver]["mean_par2_s"]),
                                   np.where(ok, wall, 2 * LIMIT).mean())
        for i, r, j in zip(indices, rows, choices):
            self.assertEqual(r["choice"], solvers[j])
            t = data.overhead[i] + float(r["inference_s"])
            elapsed = min(t + data.wall[i, j], LIMIT)
            solved = data.answered[i, j] and t + data.wall[i, j] <= LIMIT
            self.assertEqual(bool(int(r["solved"])), solved)
            self.assertAlmostEqual(float(r["elapsed_s"]), elapsed)
            self.assertAlmostEqual(float(r["par2_s"]), elapsed if solved else 2 * LIMIT)
            if bundle["probe"] is not None:
                first, budget = bundle["probe"]
                first_time = data.wall[i, first]
                success = first != j and data.answered[i, first] and first_time <= min(budget, LIMIT - t)
                if first != j:
                    t += min(first_time, budget, LIMIT - t)
                if not success:
                    success = data.answered[i, j] and t + data.wall[i, j] <= LIMIT
                    t = min(t + data.wall[i, j], LIMIT)
                self.assertEqual(bool(int(r["plan_solved"])), success)
                self.assertAlmostEqual(float(r["plan_par2_s"]), t if success else 2 * LIMIT)
        main = scores[bundle["model"].name]
        self.assertEqual(int(main["solved"]), sum(int(r["solved"]) for r in rows))
        self.assertAlmostEqual(float(main["mean_par2_s"]), np.mean([float(r["par2_s"]) for r in rows]))

    def test_family_holdout(self):
        self.assertTrue(set(self.previous.groups[self.train]).isdisjoint(self.previous.groups[self.held]))
        self.assertTrue(set(self.previous.hashes[self.train]).isdisjoint(self.previous.hashes[self.held]))
        self.verify(self.previous, self.held, "results", "artifacts/family_holdout.joblib", SOLVERS)

    def test_cross_edition(self):
        test, counts = novel_instances(self.previous, self.current)
        self.assertTrue(set(self.current.ids[test]).isdisjoint(self.previous.ids))
        self.assertTrue(set(self.current.hashes[test]).isdisjoint(self.previous.hashes))
        self.assertTrue(set(map(tuple, self.current.x[test])).isdisjoint(map(tuple, self.previous.x)))
        recorded = json.loads((ROOT / "results/external_2026/cohort.json").read_text())
        self.assertEqual(counts, {k: recorded[k] for k in counts})
        self.assertEqual(recorded["dataset_sha256"], digest(ROOT / DATASET_2026))
        self.verify(self.current, test, "results/external_2026", "artifacts/selector.joblib", SOLVERS_2026)

    def test_portable_rules_match_model(self):
        protocol = json.loads((ROOT / "results/external_2026/protocol.json").read_text())
        if protocol["model"] != "DecisionTree":
            self.skipTest("a rule export is produced for a decision tree")
        tree = json.loads((ROOT / "artifacts/selector.rules.json").read_text())["tree"]
        bundle = joblib.load(ROOT / "artifacts/selector.joblib")
        model = bundle["model"]
        cols = {feature: i for i, feature in enumerate(model.features)}
        for corpus in (self.previous, self.current):
            choices = model.costs(corpus.x).argmin(axis=1)
            for row, choice in zip(corpus.x.astype(np.float32), choices):
                node = tree
                while isinstance(node, dict):
                    branch = "le" if float(row[cols[node["feature"]]]) <= node["threshold"] else "gt"
                    node = node[branch]
                self.assertEqual(node, bundle["solvers"][choice])

    def test_union_summary_matches_solver_id_sets(self):
        summary = json.loads((ROOT / "results/solver_union.json").read_text())
        new, _ = novel_instances(self.previous, self.current)
        for data, indices, key in [(self.previous, self.held, "family_holdout_2025"),
                                   (self.current, new, "external_2026")]:
            report = summary[key]
            solved_sets = [set(data.ids[indices][data.cost[indices, j] <= LIMIT]) for j in range(3)]
            self.assertEqual(report["union_solved"], len(set.union(*solved_sets)))
            patterns = report["by_solver_set"]
            for row in patterns:
                expected = set(data.ids[indices])
                for solver, solved in zip(report["fixed_solved"], solved_sets):
                    expected = expected & solved if solver in row["solvers"] else expected - solved
                self.assertEqual(row["instances"], len(expected))
            self.assertEqual(sum(r["solvable_but_missed"] for r in patterns),
                             report["union_solved"] - report["selector_solved"])
