import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from scipy.special import logsumexp

from smtselect.coverage import completion_model as model


class CompletionTests(unittest.TestCase):
    def test_full_run_is_prioritized_before_historical_structures_are_deduplicated(self):
        from smtselect.coverage.completion_train import isolate_observations
        from smtselect.coverage.single_features import ID_FIELDS
        from smtselect.coverage.transfer_data import program_id

        shared = {key: "same formula" for key in ID_FIELDS}
        short = dict(shared, instance="f/a/short.smt2", budget_s=300)
        full = dict(shared, instance="f/b/full.smt2", budget_s=1200)
        held = dict({key: "held identity" for key in ID_FIELDS},
                    instance="f/held/test.smt2", cohort="new_query", program="held")
        self.assertEqual(isolate_observations([short, full], [held]), [full])
        held["formula_sha256"] = full["formula_sha256"]
        self.assertEqual(isolate_observations([short, full], [held]), [])
        held["formula_sha256"] = "unseen formula"
        held.update(cohort="unseen_program", program=program_id(full["instance"]))
        self.assertNotIn(full, isolate_observations([short, full], [held]))

    def test_promotion_and_serving_require_both_comparators_and_the_frozen_model(self):
        from smtselect.data import digest
        from smtselect.coverage.completion_score import promotion
        from smtselect.coverage.deployment import serving_profile

        scores = dict(prediction=dict(solved=102), control=dict(solved=101),
                      fixed={s: dict(solved=100) for s in ("z3", "cvc5", "yices2")})
        self.assertTrue(promotion(scores))
        scores["fixed"]["cvc5"]["solved"] = 102
        self.assertFalse(promotion(scores))
        scores["fixed"]["cvc5"]["solved"] = 100
        scores["control"]["solved"] = 102
        self.assertFalse(promotion(scores))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "completion/completion_primary/model.joblib"
            path.parent.mkdir(parents=True)
            path.write_bytes(b"frozen model")
            (root / "completion/release.json").write_text(json.dumps(
                dict(promoted=True, profile="completion_primary", model_sha256=digest(path))))
            self.assertEqual(serving_profile("primary", root), "completion_primary")
            path.write_bytes(b"other model")
            with self.assertRaisesRegex(ValueError, "different promoted completion"):
                serving_profile("primary", root)

    def test_short_censoring_omits_late_targets_and_zero_time_is_a_success(self):
        row, solver, interval, outcome = model.risk_rows(
            np.array([[0.0, 301.0, np.inf], [60.0, 301.0, np.inf]]), np.array([300.0, 1200.0]))
        observed = dict(zip(zip(row, solver, interval), outcome))
        self.assertEqual(len(observed), 22)
        self.assertEqual(observed[0, 0, 0], 1)
        self.assertNotIn((0, 0, 1), observed)
        self.assertNotIn((0, 1, 4), observed)
        self.assertNotIn((0, 2, 4), observed)
        self.assertEqual(observed[1, 0, 2], 1)
        self.assertEqual(observed[1, 1, 3], 0)
        self.assertEqual(observed[1, 1, 4], 1)
        self.assertEqual(observed[1, 2, 4], 0)
        self.assertNotIn((1, 0, 3), observed)

    def test_partial_set_likelihood_rewards_each_successful_solver(self):
        raw = np.array([[0.4, -0.5, 0.1], [-0.1, 0.3, 0.5]])
        allowed = np.array([[1, 1, 0], [0, 0, 1]], bool)
        weights = np.array([0.7, 1.2])
        gradient, hessian = model.set_derivatives(raw, allowed, weights)

        def loss(values):
            return np.sum(weights * (logsumexp(values, axis=1) -
                                     logsumexp(np.where(allowed, values, -np.inf), axis=1)))

        numerical = np.empty(raw.shape)
        for i in range(len(raw)):
            for j in range(3):
                change = np.zeros(raw.shape)
                change[i, j] = 1e-5
                numerical[i, j] = (loss(raw + change) - loss(raw - change)) / 2e-5
        np.testing.assert_allclose(gradient, numerical, atol=1e-6)
        self.assertTrue((gradient[allowed] < 0).all())
        self.assertTrue((gradient[~allowed] > 0).all())
        self.assertTrue((hessian > 0).all())
        complete, _ = model.set_derivatives(raw, np.ones(raw.shape, bool), weights)
        np.testing.assert_allclose(complete, 0, atol=1e-7)

    def test_fitted_heads_serve_one_formula_with_the_same_scores_as_a_batch(self):
        rng = np.random.default_rng(172)
        x = rng.normal(size=(48, 7)).astype(np.float32)
        times = rng.uniform(0.01, 1300, (48, 3))
        times[times > 900] = np.inf
        times[0] = 0
        caps = np.array([300.0] * 16 + [1200.0] * 32)
        with patch.object(model, "ROUNDS", 12):
            for method in model.METHODS:
                head = model.fit_head(method, 4, x, times, caps, np.ones(48), np.zeros(48))
                batch = head.scores(x[:3])
                self.assertEqual(batch.shape, (3, 3))
                self.assertTrue(np.isfinite(batch).all())
                one = np.vstack([head.scores(x[i:i+1]) for i in range(3)])
                np.testing.assert_allclose(one, batch, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
