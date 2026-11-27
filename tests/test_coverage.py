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
    def test_equation_elimination_keeps_satisfiability_and_is_repeatable(self):
        from smtselect.coverage.algebra import eliminate

        header = b"(set-logic QF_NIA)(declare-const x Int)(declare-const y Int)(declare-const b Bool)"
        for constraints in (
            b"(assert (= x (+ y 1)))(assert (= (* x y) 6))",
            b"(assert (= x (* 2 y)))(assert (= x 3))",
            b"(assert (or b (= x (+ y 1))))(assert (not b))(assert (= x y))",
            b"(assert (= y 0))(assert (= (mod x 2) 1))",
            b"(assert (= x x))",
        ):
            raw = header + constraints + b"(check-sat)"
            rewritten = eliminate(raw)
            answers = []
            for text in (raw, rewritten):
                solver = z3.Solver()
                solver.add(*z3.parse_smt2_string(text))
                answers.append(solver.check())
            self.assertEqual(answers[0], answers[1])
            self.assertEqual(rewritten, eliminate(raw))

    def test_anonymous_motifs_ignore_names_metadata_and_commutative_order(self):
        from smtselect.coverage.motifs import extract

        def make(x, y, term, status):
            text = f"(set-logic QF_NIA)(set-info :status {status})(declare-const {x} Int)(declare-const {y} Int)(assert (= {term} 6))(check-sat)"
            return extract(text.encode())[0]

        a = make("x", "y", "(* x y)", "sat")
        b = make("alpha", "beta", "(* beta alpha)", "unsat")
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a, make("x", "y", "(* x x)", "sat")))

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
    def test_default_selects_a_single_solver_after_shared_preprocessing(self):
        deployment = json.loads((ROOT / "single/deployment.json").read_text())

        def predict(*options):
            line = subprocess.check_output(
                [sys.executable, "-m", "smtselect", *options, "examples/product.smt2"], text=True
            )
            choice = json.loads(line)
            self.assertIn(choice["solver"], ("z3", "cvc5", "yices2"))
            self.assertNotIn("stages", choice)
            return choice["profile"], choice["solver"]

        default = predict()
        self.assertEqual(default[0], deployment["primary"]["profile"])
        self.assertEqual(default, predict("--coverage", "primary"))
        self.assertEqual(predict("--coverage", "unseen_program")[0], deployment["unseen_program"]["profile"])

    def test_reconstructed_input_order_and_coverage(self):
        from smtselect.coverage.scrambled_train import DIR as root, PROFILES, arrays
        from smtselect.coverage.motif_data import evaluation
        from smtselect.coverage.scrambled import features

        h = b"(set-logic QF_NIA)(declare-const x Int)"
        a = b"(assert (= (* x x) 4))"
        b = b"(assert (or (> x 5) (< x 0)))"
        self.assertFalse(
            np.array_equal(features(h + a + b + b"(check-sat)")[1], features(h + b + a + b"(check-sat)")[1])
        )
        for profile in PROFILES:
            d = root / profile
            train, held, _, _, _, _, _, zt, _ = arrays(profile)
            self.assertFalse(set(train) & set(held))
            bundle = joblib.load(d / "model.joblib")
            picks = bundle["ordered"].predict(zt[bundle["view"]])
            rows = read_table(d / "predictions.csv.gz")
            self.assertEqual([bundle["solvers"][j] for j in picks], [r["solver"] for r in rows])
            wall, ans, _ = evaluation("graph25" if profile == "order25" else "graph26", held)
            cost = np.array([float(r["preparation_s"]) + float(r["inference_s"]) for r in rows])
            i = np.arange(len(rows))
            result = json.loads((d / "results.json").read_text())["selector"]
            self.assertEqual(result["solved"], (ans[i, picks] & (wall[i, picks] + cost <= 1200.0)).sum())
            self.assertEqual(result["union"], (ans & (wall <= 1200.0)).any(axis=1).sum())

    def test_further_blind_panel_is_isolated_and_scored_on_live_calls(self):
        from collections import defaultdict
        from smtselect.coverage.algebra_data import DIR as algebra
        from smtselect.coverage.robust_data import DIR as robust, check
        from smtselect.coverage.robust_train import matrix
        from smtselect.fastest.profiles import collapse_local

        previous = read_table(algebra / "test_features.csv.gz")
        dev = read_table(algebra / "development_features.csv.gz")
        new = read_table(robust / "new_features.csv.gz")
        self.assertFalse({r["family"] for r in dev} & {r["family"] for r in new})
        for c in ("instance", "formula_sha256", "structure_sha256", "base_sha256"):
            self.assertFalse({r[c] for r in dev + previous} & {r[c] for r in new})
        d = robust / "robust_local"
        check(d)
        model = joblib.load(d / "model.joblib")
        selected = read_table(d / "predictions.csv.gz")
        picks = model["robust"].predict(matrix(new))
        self.assertEqual([r["solver"] for r in selected], [model["solvers"][j] for j in picks])
        success = defaultdict(list)
        for r in read_table(d / "live_runs.csv.gz"):
            self.assertIn(r["started"], ("0", "1"))
            success[r["instance"]].append((r["solver"], r["answer"] in ("sat", "unsat")))
        stable = set()
        for r in selected:
            visits = success[r["instance"]]
            self.assertEqual(len(visits), 3)
            self.assertEqual({v[0] for v in visits}, {r["solver"]})
            if sum(v[1] for v in visits) >= 2:
                stable.add(r["instance"])
        base = collapse_local(d / "test_base_runs.csv.gz")
        union = {k for k, v in base.items() if any(s in ("sat", "unsat") for s, t in v.values())}
        result = json.loads((d / "results.json").read_text())["all"]["selector"]
        self.assertEqual((result["solved"], result["union"]), (len(stable & union), len(union)))

    def test_partial_label_gradient_rewards_any_successful_solver(self):
        from scipy.special import softmax
        from smtselect.coverage.multitask import partial_gradient

        z = np.array([[0.3, -0.8, 0.5]])
        mask = np.array([[True, False, True]])
        expected = partial_gradient(z, mask)[0]
        for j in range(3):
            perturbed = np.zeros_like(z)
            perturbed[0, j] = 1.0e-5

            def loss(x):
                return -np.log(softmax(x, axis=1)[mask].sum())

            self.assertAlmostEqual(
                expected[j], (loss(z + perturbed) - loss(z - perturbed)) / 0.00002, places=6
            )
        for accepted in (np.ones_like(mask), np.zeros_like(mask)):
            np.testing.assert_array_equal(partial_gradient(z, accepted), np.zeros_like(z))

    def test_multitask_routes_reproduce_frozen_outcomes(self):
        from smtselect.coverage.multitask_train import DIR as root, PROFILES, dataset
        from smtselect.coverage.motif_data import evaluation
        from smtselect.coverage.temporal import origin

        for profile in PROFILES:
            d = root / profile
            train, test, groups, _, _, _, _, _, zt, _ = dataset(profile)
            self.assertFalse(set(train) & set(test))
            if profile == "neural25":
                self.assertFalse(set(groups) & {k.split("/")[0] for k in test})
            if profile == "neural_program26":
                self.assertFalse(set(groups) & {origin(k) for k in test})
            rows = read_table(d / "predictions.csv.gz")
            model = joblib.load(d / "model.joblib")
            np.testing.assert_array_equal(
                model["neural"].predict(zt), [model["solvers"].index(r["solver"]) for r in rows]
            )
            wall, answered, names = evaluation("graph25" if profile == "neural25" else "graph26", test)
            solved = 0
            for i, r in enumerate(rows):
                j = names.index(r["solver"])
                solved += (
                    answered[i, j]
                    and wall[i, j] + float(r["preparation_s"]) + float(r["inference_s"]) <= 1200.0
                )
            expected = json.loads((d / "results.json").read_text())["selector"]
            self.assertEqual(expected["solved"], solved)
            self.assertEqual(expected["union"], (answered & (wall <= 1200)).any(axis=1).sum())

    def test_graph_training_exclusions_choices_and_outcomes(self):
        from smtselect.coverage.motif_data import collect, evaluation
        from smtselect.coverage.motifs import DIR as graph
        from smtselect.coverage.temporal import origin
        from smtselect.data import digest

        for profile in ("graph25", "graph26", "rolling26"):
            d = graph / profile
            for f, sha in json.loads((d / "freeze.json").read_text()).items():
                self.assertEqual(digest(d / f), sha)
            tr, te = read_table(d / "training.csv.gz"), read_table(d / "predictions.csv.gz")
            for c in ("instance", "formula_sha256", "normalized_sha256", "structure_sha256", "motif_sha256"):
                self.assertFalse({r[c] for r in tr} & {r[c] for r in te})
            group = origin if profile == "graph26" else lambda k: k.split("/")[0]
            if profile != "rolling26":
                self.assertFalse({r["group"] for r in tr} & {group(r["instance"]) for r in te})
            collection = collect(profile)
            bundle = joblib.load(d / "model.joblib")
            actual = bundle["motif_rule"].predict(collection.held_z)
            self.assertEqual([bundle["solvers"][j] for j in actual], [r["solver"] for r in te])
            wall, ans, _ = evaluation(profile, collection.held)
            prep = np.array([float(r["preparation_s"]) + float(r["inference_s"]) for r in te])
            i = np.arange(len(te))
            solved = (ans[i, actual] & (wall[i, actual] + prep <= 1200.0)).sum()
            summary = json.loads((d / "results.json").read_text())["selector"]
            self.assertEqual(summary["solved"], solved)
            self.assertEqual(summary["union"], (ans & (wall <= 1200.0)).any(axis=1).sum())

    def test_deployed_repeat_coverage(self):
        from collections import defaultdict

        attempts = defaultdict(list)
        for r in read_table(DIR / "live_runs.csv.gz"):
            self.assertIn(r["started"], ("0", "1"))
            if r["answer"] in ("sat", "unsat"):
                self.assertEqual(r["started"], "1")
            attempts[r["instance"]].append(r)
        reference = {r["instance"] for r in read_table(DIR / "outcomes.csv.gz") if r["base_union"] == "1"}
        verified = set()
        for r in read_table(DIR / "predictions.csv.gz"):
            trials = attempts[r["instance"]]
            self.assertEqual(sorted(t["repeat"] for t in trials), ["0", "1", "2"])
            self.assertEqual({t["solver"] for t in trials}, {r["solver"]})
            if sum(t["answer"] in ("sat", "unsat") for t in trials) >= 2:
                verified.add(r["instance"])
        doc = json.loads((DIR / "live_results.json").read_text())
        self.assertEqual(
            (doc["covered_base_union"], doc["base_union"]), (len(reference & verified), len(reference))
        )
        self.assertEqual(doc["solved"], len(verified))

    def test_algebra_holds_out_families_and_measures_every_single_choice(self):
        from statistics import median
        from collections import defaultdict
        from smtselect.coverage.algebra_data import DIR as algebra, verify_freeze
        from smtselect.coverage.algebra_train import features

        verify_freeze()
        train, test = (read_table(algebra / (s + "_features.csv.gz")) for s in ("development", "test"))
        for field in (
            "instance",
            "family",
            "formula_sha256",
            "structure_sha256",
            "base_sha256",
            "eliminated_sha256",
        ):
            self.assertFalse({r[field] for r in train} & {r[field] for r in test})
        selected = read_table(algebra / "predictions.csv.gz")
        model = joblib.load(algebra / "model.joblib")["algebra_rule"]
        self.assertEqual(model.predict(features(test)).tolist(), [int(r["index"]) for r in selected])
        times = defaultdict(list)
        for r in read_table(algebra / "test_base_runs.csv.gz"):
            times[r["instance"], r["solver"]].append(
                float(r["seconds"]) if r["result"] in ("sat", "unsat") else float("inf")
            )
        union = {k for (k, s), values in times.items() if median(values) <= 5}
        observed = defaultdict(list)
        for r in read_table(algebra / "live_runs.csv.gz"):
            self.assertIn(r["started"], ("0", "1"))
            observed[r["instance"]].append(r)
        solved = set()
        for r in selected:
            visits = observed[r["instance"]]
            self.assertEqual(len(visits), 3)
            self.assertEqual({v["solver"] for v in visits}, {r["solver"]})
            if sum(v["answer"] in ("sat", "unsat") for v in visits) >= 2:
                solved.add(r["instance"])
        summary = json.loads((algebra / "results.json").read_text())["all"]["selector"]
        self.assertEqual((summary["solved"], summary["union"]), (len(solved & union), len(union)))

    def test_public_cohorts_and_online_models(self):
        from smtselect.coverage.official import prepare as historical
        from smtselect.coverage.official_model import transform
        from smtselect.coverage.rewrite_model import encode
        from smtselect.coverage.temporal import SIGNATURES, origin
        from smtselect.fastest.train import feature_index

        before, after, _, held, new = historical()
        signatures = feature_index(SIGNATURES)
        for src in ("family25", "cross26", "temporal26", "program26"):
            d = ROOT / "official" / src
            inputs, ix = (before, held) if src == "family25" else (after, new)
            ids = inputs.ids[ix].tolist()
            tr = read_table(d / "development_ids.csv.gz")
            self.assertFalse(set(r["instance"] for r in tr) & set(ids))
            if src == "family25":
                self.assertFalse({r["instance"].split("/")[0] for r in tr} & {k.split("/")[0] for k in ids})
            if src == "program26":
                self.assertFalse({origin(r["instance"]) for r in tr} & {origin(k) for k in ids})
            bundle = joblib.load(d / "model.joblib")
            x = transform(inputs.x[ix])
            if bundle.get("enriched", False):
                self.assertFalse(
                    {signatures[r["instance"]]["normalized_sha256"] for r in tr}
                    & {signatures[k]["normalized_sha256"] for k in ids}
                )
                extra = encode(np.array([[float(signatures[k][col]) for col in COLUMNS] for k in ids]))
                x = np.column_stack((x, extra))
            pred = read_table(d / "predictions.csv.gz")
            self.assertEqual(ids, [r["instance"] for r in pred])
            chosen = np.array([bundle["solvers"].index(r["solver"]) for r in pred])
            np.testing.assert_array_equal(chosen, bundle["official"].predict(x))
            w, ans = inputs.wall[ix], inputs.answered[ix]
            clock = np.array([float(r["overhead_s"]) for r in pred])
            good = ans[np.arange(len(ix)), chosen] & (w[np.arange(len(ix)), chosen] + clock <= 1200.0)
            summary = json.loads((d / "results.json").read_text())["selector"]
            self.assertEqual(summary["solved"], int(good.sum()))
            self.assertEqual(summary["union"], int((ans & (w <= 1200.0)).any(axis=1).sum()))

    def test_live_execution_rejects_a_schedule(self):
        for args in (["--plan", "--run", "examples/commands.json"], ["--plan"], ["--fixed-plan", "unused.json"]):
            with self.subTest(args=args):
                result = subprocess.run(
                    [sys.executable, "-m", "smtselect", *args, "examples/product.smt2"],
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
            for profile in ("panel", "rewrite", "algebra", "robust_local"):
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
