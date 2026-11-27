import unittest

import numpy as np

from smtselect.coverage.family_model import Regions, prefer


class FamilyTransferTests(unittest.TestCase):
    def test_local_and_unseen_formulas_get_one_learned_choice(self):
        stats = Regions(None, None, None, np.array([[0, 2, 8], [9, 9, 9]]), np.array([10, 9]),
                        np.array([[22, 19, 4], [310, 180, 225]]), np.array([22, 340]), 0)
        nearest = np.array([0, 0, 1]), np.array([0.5, 2.0, 0.4])
        local = ("local", "", 32, 1.1, None, 0)
        np.testing.assert_array_equal(stats.actions(local, nearest), [2, 0, 0])
        raw = np.array([[0, 0.2, 0.4], [0, 0.4, 0], [0.0, 0.3, 0]])
        limited = ("guard", "boost", 32, 1.1, 0.12, 0)
        unrestricted = ("guard", "boost", 32, 1.1, None, 0)
        np.testing.assert_array_equal(stats.actions(limited, nearest, raw), [2, 1, 1])
        np.testing.assert_array_equal(stats.actions(unrestricted, nearest, raw), [2, 0, 1])

    def test_equal_evidence_uses_only_the_training_anchor(self):
        self.assertEqual(prefer(np.array([1, 1, 1]), 2), 2)
        stats = Regions(None, None, None, np.array([[2, 2, 2]]), np.array([2]), np.array([[2, 2, 2]]),
                        np.array([2]), 1)
        selected = stats.actions(("local", "", 128, 1.1, None, 12), (np.array([0]), np.array([0.2])))
        np.testing.assert_array_equal(selected, [1])
