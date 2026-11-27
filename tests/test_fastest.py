import json
import subprocess
import sys
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import joblib
import numpy as np
import z3

from smtselect.fastest.local import ROOT, first_query
from smtselect.fastest.models import winners
from smtselect.fastest.preprocess import normalize, prepare
from smtselect.fastest.profiles import PROFILES
from smtselect.fastest.panel import PANEL, capped, check_panel_lock
from smtselect.fastest.score import check_lock
from smtselect.fastest.train import array, feature_index
from smtselect.fastest.tree import column_names
from smtselect.fastest.models import inputs
from smtselect.study.data import ROOT as HISTORICAL
from smtselect.study.data import read_table


class NormalizationTests(unittest.TestCase):
    def test_semantics_and_stability(self):
        prefix = b"(set-logic QF_NIA)\n(declare-const x Int)\n(declare-const y Int)\n"
        for assertions in [
            b"(assert (and (> x 0) (= (* x y) 8) (> x 0)))",
            b"(assert true)(assert (= (+ (* 2 x) y) (- x y)))",
            b"(assert false)(assert (> y 0))",
            b"(assert (= (+ x 0) x))",
        ]:
            raw = prefix + assertions + b"(check-sat)"
            normalized = normalize(raw)
            lhs = z3.And(*z3.parse_smt2_string(raw))
            rhs = z3.And(*z3.parse_smt2_string(normalized))
            test = z3.Solver()
            test.add(z3.Xor(lhs, rhs))
            self.assertEqual(test.check(), z3.unsat)
            normalize(prefix + b"(assert (> y 0))(check-sat)")
            self.assertEqual(normalized, normalize(raw))

    def test_first_check_sat_scopes(self):
        raw = b"""(set-logic QF_NIA)(declare-const x Int)(push 1)(assert false)(pop 1)
        (assert (= x 3))(set-info :status sat)(check-sat)(push 1)(assert false)(check-sat)"""
        result = first_query(raw)
        self.assertEqual(result.count(b"(check-sat)"), 1)
        self.assertNotIn(b"false", result)
        self.assertNotIn(b":status", result)

    def test_ties_and_timeout_do_not_form_a_winner(self):
        wall = np.array([[1.0, 1.0, 6.0], [2.0, 3.0, 6.0], [6.0, 6.0, 6.0], [5.0, 4.0, 3.0]])
        ans = np.array([[1, 1, 0], [0, 1, 1], [1, 1, 1], [1, 0, 0]], bool)
        y, _ = winners(wall, ans, 5.0)
        np.testing.assert_array_equal(y, [-1, 1, -1, 0])


class FastestReleaseTests(unittest.TestCase):
    def test_grouped_manifests_and_frozen_inference(self):
        development = feature_index(ROOT / "development_features.csv.gz")
        test = feature_index(ROOT / "test_features.csv.gz")
        fresh = feature_index(ROOT / "local/test_features.csv.gz")
        for field in ("family", "instance", "formula_sha256", "structure_sha256", "normalized_sha256"):
            held = {r[field] for r in [*test.values(), *fresh.values()]}
            self.assertFalse(held & {r[field] for r in development.values()})
        for src in PROFILES:
            d = ROOT / src
            rows = read_table(d / "development.csv.gz")
            by_group = {}
            for r in rows:
                self.assertEqual(by_group.setdefault(r["instance"].split("/")[0], r["fold"]), r["fold"])
            pred = read_table(d / "test_predictions.csv.gz")
            ids = [r["instance"] for r in pred]
            self.assertEqual(ids, [r["instance"] for r in read_table(d / "test_ids.csv.gz")])
            x = array([(fresh if src == "local" else test)[k] for k in ids])
            model = joblib.load(d / "model.joblib")
            for role in (
                "selected",
                "cluster",
                "cluster_only",
                "raw_direct",
                "majority",
                "paper_pwc",
                "paper_ehm",
                "paper_cluster",
            ):
                probs, group = model["routes"][role].predict(x)
                np.testing.assert_allclose(probs.sum(axis=1), 1.0)
                np.testing.assert_array_equal(probs.argmax(axis=1), [int(r[role]) for r in pred])
                if role in ("cluster", "cluster_only"):
                    np.testing.assert_array_equal(group, [int(r[role + "_cluster"]) for r in pred])
                    self.assertEqual(model["routes"][role].clusters.sizes.sum(), len(rows))

    def test_accuracy_and_solved_union_from_individual_records(self):
        check_lock()
        check_panel_lock()
        for src in (*PROFILES, "panel"):
            d = ROOT / src
            report = json.loads((d / "results.json").read_text())
            names, limit = report["solvers"], report["limit_s"]
            pred = read_table(d / "test_predictions.csv.gz")
            label_file = (HISTORICAL / src if src in ("comp24", "cav25") else d) / "test_labels.csv.gz"
            by_id = feature_index(label_file)
            hits, true, gained, lost, ties, failed = 0, Counter(), 0, 0, 0, 0
            for r in pred:
                label = by_id[r["instance"]]
                times = sorted(
                    (float(label[s + "_wall_s"]), j)
                    for j, s in enumerate(names)
                    if label[s + "_result"] in ("sat", "unsat") and float(label[s + "_wall_s"]) <= limit
                )
                if not times:
                    failed += 1
                elif len(times) >= 2 and times[0][0] == times[1][0]:
                    ties += 1
                else:
                    j = times[0][1]
                    true[j] += 1
                    chosen, base = int(r["cluster"]) == j, int(r["majority"]) == j
                    hits += chosen
                    gained += chosen and not base
                    lost += base and not chosen
            self.assertEqual((failed, ties), (report["all_failed"], report["valid_ties"]))
            self.assertEqual(len(pred) - failed, report["oracle"]["solved"])
            self.assertEqual([true[i] for i in range(3)], report["winner_counts"])
            score = report["scores"]["cluster"]
            self.assertEqual(
                (hits, gained, lost),
                (score["correct"], score["gained_over_majority"], score["lost_to_majority"]),
            )
            self.assertAlmostEqual(hits / sum(true.values()), score["accuracy"])

    def test_fresh_local_trial_medians_and_cpu_assignment(self):
        for dest in (ROOT / "local", PANEL):
            for stage in ("development", "test"):
                trials = defaultdict(list)
                for r in read_table(dest / f"{stage}_runs.csv.gz"):
                    trials[r["instance"], r["solver"]].append(r)
                labels = read_table(
                    dest
                    / (f"{stage}_labels.csv.gz" if dest == PANEL or stage == "test" else "development.csv.gz")
                )
                for r in labels:
                    for s in ("z3", "cvc5", "yices2"):
                        t = trials[r["instance"], s]
                        self.assertEqual(sorted(int(a["repeat"]) for a in t), [0, 1, 2])
                        self.assertEqual(len({a["cpu"] for a in t}), 1)
                        times = [
                            float(a["seconds"]) if a["result"] in ("sat", "unsat") else float("inf")
                            for a in t
                        ]
                        if np.isfinite(median(times)):
                            self.assertAlmostEqual(median(times), float(r[s + "_wall_s"]))
                        else:
                            self.assertNotIn(r[s + "_result"], ("sat", "unsat"))

    def test_panel_tree_paths_match_deployment_and_disjoint_sampling(self):
        dev, test = [read_table(PANEL / f"{s}_features.csv.gz") for s in ("development", "test")]
        for field in ("family", "instance", "formula_sha256", "structure_sha256", "normalized_sha256"):
            self.assertFalse({r[field] for r in dev} & {r[field] for r in test})
        for part, rows in (("development", dev), ("test", test)):
            self.assertEqual(
                capped(read_table(ROOT / f"{part}_features.csv.gz"), 256), [r["instance"] for r in rows]
            )
        route = joblib.load(PANEL / "model.joblib")["routes"]["cluster"]
        manifest = read_table(PANEL / "test_predictions.csv.gz")
        x = array(test)
        prob, group = route.predict(x)
        self.assertEqual(prob.argmax(axis=1).tolist(), [int(r["cluster"]) for r in manifest])
        self.assertEqual(group.tolist(), [int(r["group"]) for r in manifest])
        z = inputs(x, route.config.view).astype(np.float32)
        names = column_names(route.config.view)
        for i, k in enumerate(group):
            for cond in route.clusters.paths[k]:
                val = float(z[i, names.index(cond["feature"])])
                self.assertEqual(val <= cond["threshold"], cond["operator"] == "<=")

    def test_live_normalized_bytes_reach_only_the_predicted_solver(self):
        path = Path("examples/product.smt2")
        item = prepare(path)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            helper = root / "observe.py"
            seen = root / "seen"
            helper.write_text(
                "import sys,hashlib,pathlib\nfrom pathlib import Path\n"
                "with Path(sys.argv[1]).open('a') as f: f.write(sys.argv[2]+' '+hashlib.sha256(Path(sys.argv[3]).read_bytes()).hexdigest()+'\\n')\nprint('sat')\n"
            )
            commands = root / "commands.json"
            commands.write_text(
                json.dumps({s: [sys.executable, str(helper), str(seen), s] for s in PROFILES["local"][1]})
            )
            data = json.loads(
                subprocess.check_output(
                    [
                        sys.executable,
                        "-m",
                        "smtselect",
                        "--fastest",
                        "local",
                        "--run",
                        str(commands),
                        str(path),
                    ],
                    text=True,
                )
            )
            self.assertEqual(data["run"]["answer"], "sat")
            self.assertEqual(seen.read_text().splitlines(), [data["solver"] + " " + item.normalized_sha])
            self.assertGreaterEqual(
                data["cluster"]["train_formulas"], sum(data["cluster"]["train_unique_winners"].values())
            )


if __name__ == "__main__":
    unittest.main()
