import json
import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

from smtselect.coverage.single_features import ID_FIELDS, features
from smtselect.coverage.single_score import grade
from smtselect.coverage.single_train import isolated
from smtselect.coverage.standalone import SOLVERS


class SingleEngineTests(unittest.TestCase):
    def test_released_2026_hits_and_live_launches_match_the_per_instance_records(self):
        from smtselect.coverage.single_features import DIR
        from smtselect.coverage.standalone import DIR as reference_dir, LIMIT
        from smtselect.study.data import read_table

        trials = read_table(reference_dir / "reference.csv.gz")
        candidates = {r["instance"]: {} for r in trials}
        for r in trials:
            observed = candidates[r["instance"]]
            self.assertNotIn(r["solver"], observed)
            observed[r["solver"]] = r["status"] in ("sat", "unsat") and float(r["seconds"]) <= LIMIT
        self.assertTrue(all(set(s) == set(SOLVERS) for s in candidates.values()))
        union = {k for k, results in candidates.items() if any(results.values())}
        deployment = json.loads((DIR / "deployment.json").read_text())
        for role in ("primary", "unseen_program"):
            path = DIR / deployment[role]["profile"]
            selected = read_table(path / "predictions.csv.gz")
            choices = {r["instance"]: r["solver"] for r in selected}
            self.assertEqual(len(choices), len(selected))
            self.assertEqual(choices.keys(), candidates.keys())
            correct = sum(candidates[k][s] for k, s in choices.items())
            result = json.loads((path / "results.json").read_text())["1200"]
            prediction = result["prediction"]
            self.assertEqual((correct, len(union)), (prediction["solved"], prediction["union"]))
            if role == "primary":
                live = read_table(path / "live.csv.gz")
                self.assertEqual(len(live), len(choices))
                self.assertEqual({r["instance"]: r["solver"] for r in live}, choices)
                self.assertTrue(all(int(r["launched"]) in (0, 1) for r in live))
                actual = {
                    r["instance"] for r in live
                    if r["answer"] in ("sat", "unsat") and float(r["elapsed_s"]) <= LIMIT
                }
                report = json.loads((path / "live_results.json").read_text())
                self.assertEqual(sum(int(r["launched"]) for r in live), report["launches"])
                self.assertEqual(len(actual & union), report["selector"]["solved"])
                self.assertEqual(len(actual - union), report["successes_outside_reference"])

    def test_each_resample_compares_against_its_own_strongest_fixed_solver(self):
        from smtselect.coverage.paired_intervals import coverage_stats

        # Columns give union, selected hits, then Z3, cvc5 and Yices2 hits.
        counts = np.array([[5, 4, 5, 0, 0], [5, 4, 0, 5, 1], [10, 8, 5, 5, 1]])
        metrics = coverage_stats(counts)
        np.testing.assert_equal(metrics[:, 0], [80, 80, 80])
        np.testing.assert_equal(metrics[:, 1], [-20, -20, 30])
        np.testing.assert_equal(metrics[:, 2], [-20, 80, 30])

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
        self.assertEqual(score["prediction"]["solved"], 2)
        self.assertEqual(score["by_solvable_set"]["z3|cvc5"]["correct_choice"], 1)
        self.assertEqual(score["by_solvable_set"]["z3"]["wrong_choice"], 1)
        self.assertEqual(score["by_solvable_set"]["none"]["wrong_choice"], 0)
        self.assertEqual(score["where_choice_matters"]["one"]["eligible"], 2)
        self.assertEqual(score["where_choice_matters"]["one"]["correct_choice"], 1)
        self.assertAlmostEqual(score["where_choice_matters"]["two"]["expected_uniform_random_hits"], 2/3)
        self.assertEqual(score["lost_to_overhead"], 1)
        self.assertEqual(score["hindsight_one_solver_per_cluster_ceiling"], 2)
        self.assertEqual(score["gained_over_best_fixed"] - score["lost_to_best_fixed"], -1)
        self.assertEqual([r["in_union"] for r in detail], [1, 1, 0, 1])
        with self.assertRaisesRegex(ValueError, "three independent"):
            grade(pred, runs[:-1], (10.0,))

    def test_live_repetition_cannot_change_membership_in_the_reference_set(self):
        from smtselect.coverage import single_live

        choices = ["cvc5", "yices2", "z3", "yices2"]
        success_sets = [{"z3", "cvc5"}, {"z3"}, set(), {"yices2"}]
        actual = ["unknown", "sat", "sat", "sat"]
        predictions = [dict(instance=str(i), solver=s) for i, s in enumerate(choices)]
        tables = {
            "predictions.csv.gz": predictions,
            "live.csv.gz": [dict(r, launched=1, elapsed_s=2, answer=a) for r, a in zip(predictions, actual)],
            "reference.csv.gz": [
                dict(instance=str(i), solver=s, status="sat" if s in allowed else "timeout", seconds=1)
                for i, allowed in enumerate(success_sets) for s in SOLVERS
            ],
        }
        with (
            patch.object(single_live, "read_table", side_effect=lambda path: tables[path.name]),
            patch.object(single_live, "known_answers", return_value={}),
            patch.object(single_live, "put_json") as write,
            redirect_stdout(io.StringIO()),
        ):
            single_live.score("test")
        report = write.call_args.args[1]
        self.assertEqual((report["prediction"]["solved"], report["prediction"]["union"]), (2, 3))
        self.assertEqual(report["reference_hits_missing_in_live"], 1)
        self.assertEqual(report["reference_misses_solved_in_live_union"], 1)
        self.assertEqual(report["successes_outside_reference"], 1)
        timing = report["timing_all_instances"]
        self.assertEqual(timing["selector"]["solved"], 3)
        self.assertEqual(timing["selector"]["mean_par2_s"], (3 * 2 + 2400) / 4)
        self.assertEqual(timing["z3"]["mean_par2_s"], (2 + 2 * 2400) / 4)

    def test_incidence_graph_tracks_variable_identity_across_atoms(self):
        from smtselect.coverage.incidence import features as incidence, NAMES

        raw = b"""(set-logic QF_NIA)
(declare-const x Int)(declare-const y Int)(declare-const z Int)(declare-const w Int)
(assert (= (* x x) y))(assert (> z w))(check-sat)"""
        v, _ = incidence(raw)
        fields = dict(zip(NAMES, v))
        self.assertEqual(fields["components"], 2)
        self.assertEqual(fields["repeated_factor_products"], 1)
        self.assertEqual(fields["nonlinear_variables"], 2)
        self.assertEqual(fields["incidence_edges"], 4)
        link = raw.replace(b"(check-sat)", b"(assert (> y z))(assert (< x y))(check-sat)")
        f = dict(zip(NAMES, incidence(link)[0]))
        self.assertEqual(f["components"], 1)
        self.assertEqual(f["cycle_rank"], 1)
        self.assertEqual(f["linear_nonlinear_bridge_variables"], 2)
        np.testing.assert_equal(incidence(link.replace(b"x", b"anonymous"))[0], incidence(link)[0])

    def test_late_completion_and_one_action_from_two_probabilities(self):
        from smtselect.coverage.window_model import targets, probabilities, DeadlinePolicy

        times = np.array([[2.0, 505.0, np.inf], [300.0, 1199.0, 5.0]])
        early, late, final = targets(times)
        np.testing.assert_array_equal(early, [[1, 0, 0], [1, 0, 1]])
        np.testing.assert_array_equal(late, [[0, 1, 0], [0, 1, 0]])
        np.testing.assert_array_equal(early + late, final)
        np.testing.assert_equal(probabilities(early, late, None, "two_windows"), final)

        class Head:
            def __init__(self, s):
                self.s = s

            def scores(self, z):
                return np.tile(self.s, (len(z), 1))

        p = DeadlinePolicy(
            "forest", 0, "two_windows", 0.0, early=Head([0.25, 0.75, 0.2]), late=Head([0.6, 0.01, 0.05])
        )
        np.testing.assert_equal(p.choose(np.ones((3, 2))), [0, 0, 0])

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

    def test_pairwise_gate_routes_only_one_action_and_ignores_agreement_labels(self):
        from smtselect.coverage.motifs import WIDTH
        from smtselect.coverage.pair_gate import fit, route

        scores = np.array([[.8, .95, .2], [.3, .7, .1], [.5, .5, .99], [.9, .2, .8]])
        np.testing.assert_array_equal(route(scores, .5), [2, 1, 0, 1])
        np.testing.assert_array_equal(route(scores, 1.), [2, 0, 0, 2])
        z = np.ones((4, WIDTH + 1))
        labels = np.array([[1, 0, 0], [1, 1, 1], [0, 0, 0], [1, 0, 0]], dtype=bool)
        heads = fit("extra", z, labels, np.ones(4))
        np.testing.assert_allclose(heads.predict(z[:1]), [[.25, .25, .5]])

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

    def test_live_and_training_precision_match_before_feature_transforms(self):
        from smtselect.coverage.single_model import design

        raw, counts, _ = features(Path("examples/product.smt2").read_bytes())
        native = design(raw[None, :], counts[None, :])
        training = design(raw.astype(np.float32)[None, :], counts[None, :])
        np.testing.assert_array_equal(native.view(np.uint32), training.view(np.uint32))

    def test_input_cannot_replace_the_registered_engine(self):
        from smtselect.features import formula_input

        raw = Path("examples/product.smt2").read_bytes()
        for command in (b"(set-option :use-portfolio true)", b"(set-option :tactic.default_tactic qfnia)"):
            with self.assertRaisesRegex(ValueError, "single-engine"):
                formula_input(raw.replace(b"(set-logic QF_NIA)", b"(set-logic QF_NIA)" + command))
        formula_input(
            raw.replace(b"(set-logic QF_NIA)", b"(set-logic QF_NIA)(set-option :use-portfolio false)")
        )

    def test_example_commands_use_the_registered_engine_settings(self):
        configs = json.loads(Path("examples/commands.json").read_text())
        official = json.loads(Path("studies/coverage/standalone/commands.json").read_text())
        for solver in SOLVERS:
            self.assertEqual(configs[solver][1:], official["solvers"][solver]["options"])
        self.assertIn("--no-use-portfolio", configs["cvc5"])
        self.assertTrue(configs["z3"][-1].endswith("simplify smt)"))
