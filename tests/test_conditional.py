import unittest

import numpy as np
from scipy import sparse

from smtselect.coverage import conditional_model as conditional, context_graph
from smtselect.coverage.motifs import WIDTH as OLD_WIDTH


class ConditionalTests(unittest.TestCase):
    def test_single_and_multi_solver_payoffs(self):
        np.testing.assert_array_equal(conditional.PAYOFF[[0, 2, 5]], [[1, 0, 0], [1, 1, 0], [0, 1, 1]])
        # A known SAT case has winning set {Z3, cvc5}. The chosen class shares its payoff across both.
        distribution = conditional.ClassProbabilities(np.array([2]), None)
        joint = conditional.ClassProbabilities(np.array([2 + 6]), None)
        classifier = conditional.Collection(distribution, joint)
        scores = classifier.scores(np.zeros((2, 1)), ("flat", "joint"))
        self.assertTrue(np.all(scores["flat"][:, 0] == scores["flat"][:, 1]))
        self.assertTrue(np.all(scores["flat"][:, 1] > scores["flat"][:, 2]))
        np.testing.assert_array_equal(scores["joint"], scores["flat"])

    def test_gate_handles_one_answer_class_and_uninformative_formulas(self):
        rng = np.random.default_rng(73)
        z = rng.normal(size=(24, OLD_WIDTH*2 + 4)).astype("f")
        small = sparse.random(24, context_graph.WIDTH, density=0.001, random_state=42, format="csr")
        truth = np.zeros(24, dtype=int)
        positive = np.tile([True, False, True], (24, 1))
        model = conditional.AnswerHead.fit(z, small, positive, truth, np.ones(len(z)), {"forest": conditional.METHODS})
        observed = model.scores(z[:2], small[:2], {"forest": conditional.METHODS})
        for key, score in observed.items():
            np.testing.assert_array_almost_equal(score, [[1/3, -2/3, 1/3]] * 2)
            single = model.scores(z[:1], small[:1], {"forest": (key[1],)})[key]
            np.testing.assert_array_equal(score[:1], single)
        equal = np.zeros_like(positive)
        empty = conditional.AnswerHead.fit(z, small, equal, np.full(len(z), -1), np.ones(len(z)), {"forest": ("flat",)})
        out = empty.scores(z[:1], small[:1], {"forest": ("flat",)})
        np.testing.assert_array_equal(out["forest", "flat"], [[0, 0, 0]])
        with self.assertRaisesRegex(ValueError, "historical"):
            conditional.AnswerHead.fit(z, small, positive, np.full(len(z), -1), np.ones(len(z)), {"forest": ("flat",)})

    def test_answer_annotation_does_not_enter_the_online_features(self):
        from smtselect.coverage.single_features import features

        template = b"(set-logic QF_NIA)(set-info :status %s)(declare-const x Int)(assert (> (* x x) 7))(check-sat)"
        left, right = template % b"sat", template % b"unsat"
        for extract in (features, context_graph.extract):
            a, b = extract(left), extract(right)
            self.assertEqual(a[-1], b[-1])
            for x, y in zip(a[:-1], b[:-1]):
                np.testing.assert_array_equal(x, y)
