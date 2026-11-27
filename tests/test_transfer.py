import json
import unittest
from unittest.mock import patch

import numpy as np
from scipy import sparse

from smtselect.coverage import context_graph, context_model
from smtselect.coverage.motifs import WIDTH as MOTIFS
from smtselect.coverage.transfer_score import compare
from smtselect.coverage.transfer_sessions import positions
from smtselect.coverage.standalone import SOLVERS
from smtselect.fastest.local import query_snapshots


class TransferTests(unittest.TestCase):
    def test_paired_single_action_ceiling_uses_overlap_even_when_chosen_solver_missed(self):
        from smtselect.coverage.stability import reconcile

        evidence = [
            dict(instance="a", first={"z3", "cvc5"}, chosen="cvc5", witness=True),
            dict(instance="b", first={"z3", "cvc5"}, chosen="yices2", witness=False),
            dict(instance="c", first={"yices2"}, chosen="cvc5", witness=False),
            dict(instance="d", first={"z3"}, chosen="z3", witness=False),
        ]
        second = {"b": {"cvc5"}, "c": {"cvc5"}, "d": set()}
        report, _ = reconcile(evidence, second)
        self.assertEqual(report["eligible_instance_rounds"], 7)
        self.assertEqual(report["maximum_deterministic_hits"], 6)
        self.assertEqual(report["disjoint_successful_sets"], 1)
        self.assertEqual(report["second_union_empty"], 1)
        self.assertEqual(report["selected_hits"], 4)
        with self.assertRaisesRegex(ValueError, "repeat panel"):
            reconcile(evidence, {"c": {"cvc5"}, "d": set()})

    def test_measurements_use_only_cores_assigned_by_slurm(self):
        from smtselect.coverage import transfer_data as t

        with (patch.dict(t.os.environ, {"SLURM_JOB_ID": "7", "SLURM_JOB_NUM_NODES": "1"}),
              patch.object(t.os, "uname") as hostname, patch.object(t.subprocess, "check_output") as report,
              patch.object(t.os, "sched_getaffinity", return_value=set(range(3, 12))),
              patch.object(t.os, "sched_setaffinity") as apply):
            hostname.return_value.nodename = "node4"
            report.return_value = "   Nodes=node4 CPU_IDs=1-4,8-9 Mem=0 GRES=\n"
            t.bind_allocation()
            apply.assert_called_once_with(0, {3, 4, 8, 9})
            report.return_value = "   Nodes=node4 CPU_IDs=40-44 Mem=0 GRES=\n"
            with self.assertRaisesRegex(ValueError, "excludes"):
                t.bind_allocation()

    def test_published_cav_graph_hits_match_three_independent_runs_per_formula(self):
        from smtselect.study.data import read_table
        from smtselect.coverage.single_features import DIR as single
        from smtselect.coverage.single_train import PROGRAM_FOLDS
        from smtselect.coverage.transfer_data import DIR as transfer

        totals = np.zeros(3 + len(SOLVERS), dtype=int)
        seen = set()
        for fold in PROGRAM_FOLDS:
            valid = {}
            for r in read_table(single / fold / "reference.csv.gz"):
                candidates = valid.setdefault(r["instance"], {})
                self.assertNotIn(r["solver"], candidates)
                candidates[r["solver"]] = r["status"] in {"sat", "unsat"} and float(r["seconds"]) <= 300.0
            held = read_table(transfer / ("structure_" + fold) / "predictions.csv.gz")
            self.assertEqual({r["instance"] for r in held}, set(valid))
            for r in held:
                key = r["instance"]
                self.assertNotIn(key, seen)
                seen.add(key)
                flags = valid[key]
                self.assertEqual(set(flags), set(SOLVERS))
                totals += [any(flags.values()), flags[r["solver"]], flags[r["baseline_solver"]], *(flags[s] for s in SOLVERS)]
        report = json.loads((transfer / "cav_results.json").read_text())["combined"]
        self.assertEqual(report["total"], len(seen))
        self.assertEqual(totals.tolist(), [report["prediction"]["union"], report["prediction"]["solved"],
                         report["control"]["solved"], *(report["fixed"][s]["solved"] for s in SOLVERS)])

    def test_snapshots_follow_query_positions_and_pop_scoped_declarations(self):
        raw = b"""(set-logic QF_NIA)
(set-info :status unknown) (declare-const x Int) (assert (> x 0)) (check-sat)
(push 1) (declare-const y Int) (assert (= x (* y y))) (check-sat)
(push 1) (assert (= y 0)) (check-sat)
(pop 2) (assert (< x 10)) (check-sat) (exit)"""
        selected = dict(query_snapshots(raw, {2, 4}))
        self.assertEqual(set(selected), {2, 4})
        second, fourth = selected[2], selected[4]
        self.assertIn(b"(assert (> x 0))", second)
        self.assertIn(b"(declare-const y Int)", second)
        self.assertNotIn(b"(assert (= y 0))", second)
        self.assertIn(b"(assert (< x 10))", fourth)
        self.assertNotIn(b" y ", fourth)
        self.assertNotIn(b"set-info", fourth)
        self.assertEqual(fourth.count(b"check-sat"), 1)
        self.assertEqual(positions("s", 1), set())
        self.assertEqual(positions("s", 4), {2, 3, 4})
        sample = positions("s", 80)
        self.assertEqual(len(sample), 8)
        self.assertNotIn(1, sample)
        from smtselect.coverage.transfer_data import program_id

        session = "20260619-elster/example.smt2"
        self.assertEqual(program_id(session), session)
        self.assertEqual(program_id("20260619-elster/example/q000054.smt2"), session)

    def test_graph_preserves_shared_symbols_and_direction(self):
        pre = b"(set-logic QF_NIA)(declare-const x Int)(declare-const y Int)(declare-const z Int)"
        def counts(body):
            return context_graph.extract(pre + body + b"(check-sat)")[0]
        shared = b"(assert (< (* x y) x))(assert (> y z))"
        rename_and_commute = b"(assert (> x z))(assert (< (* x y) y))"
        np.testing.assert_array_equal(counts(shared), counts(rename_and_commute))
        self.assertFalse(np.array_equal(counts(shared), counts(shared.replace(b"y z", b"x z"))))
        self.assertFalse(np.array_equal(counts(shared), counts(shared.replace(b"(< (* x y) x)", b"(< x (* x y))"))))
        self.assertEqual(counts(shared).reshape(5, -1).sum(axis=1).tolist(),
                         [int(counts(shared)[:context_graph.BINS].sum())] * 5)

    def test_graph_model_handles_all_multilabel_success_patterns_and_empty_neighbor_set(self):
        rng = np.random.default_rng(121)
        z = rng.normal(size=(48, 2 * MOTIFS + 4)).astype("f")
        raw = np.zeros((48, context_graph.WIDTH), np.float32)
        raw[:, :23] = rng.integers(0, 4, (48, 23))
        graph = sparse.csr_matrix(raw)
        y = np.array([[bool(k & (1 << i)) for i in range(3)] for k in range(8)] * 6)
        head = context_model.fit_head(z, graph, y, np.ones(len(z)), ("near8", "ridge"))
        batch = head.predict(z[:3], graph[:3], ("near8", "ridge"))
        for key, score in batch.items():
            only = np.vstack([head.predict(z[i:i+1], graph[i:i+1], (key,))[key] for i in range(3)])
            np.testing.assert_allclose(only, score, atol=1e-5)
        same = context_model.fit_head(z, graph, np.ones(y.shape, bool), np.ones(len(z)), ("near8",))
        np.testing.assert_array_equal(same.predict(z[:1], graph[:1], ("near8",))["near8"], np.zeros((1, 3)))

    def test_identical_features_can_conflict_even_with_multilabel_success(self):
        from smtselect.coverage.transfer_diagnostics import ceiling

        result = ceiling(["a", "a", "a", "b", "b"], [
            [1, 1, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0], [1, 0, 0]])
        self.assertEqual((result["union"], result["best_possible_hits"]), (4, 3))
        self.assertEqual(result["cells_with_conflicting_choices"], 1)

    def test_promotion_requires_a_fresh_gain_and_retains_published_hits(self):
        from smtselect.coverage.transfer_release import promotes

        def score(hits):
            return {"prediction": {"solved": hits}, "control": {"solved": 100}}
        self.assertFalse(promotes(score(100), score(1067), 1066))
        self.assertFalse(promotes(score(110), score(1065), 1066))
        self.assertTrue(promotes(score(101), score(1066), 1066))

    def test_compare_counts_gains_and_losses_with_partial_success_sets(self):
        choices = [("cvc5", "z3"), ("cvc5", "z3"), ("yices2", "z3"), ("cvc5", "cvc5")]
        sets = [{"z3", "cvc5"}, {"z3"}, {"yices2"}, set()]
        rows = [dict(instance=f"fam/{i}", program="p", solver=a, baseline_solver=b, preparation_s=0,
                     inference_s=0, baseline_inference_s=0, baseline_preparation_s=0)
                for i, (a, b) in enumerate(choices)]
        runs = [dict(instance=r["instance"], solver=s, status="sat" if s in valid else "timeout", seconds=1)
                for r, valid in zip(rows, sets) for s in SOLVERS]
        result, _ = compare(rows, runs, 300.0)
        self.assertEqual(result["prediction"]["solved"], 2)
        self.assertEqual(result["prediction"]["union"], 3)
        self.assertEqual((result["gained_over_control"], result["lost_to_control"]), (1, 1))
