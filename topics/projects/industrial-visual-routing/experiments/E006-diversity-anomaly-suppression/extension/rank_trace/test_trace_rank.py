import unittest

import numpy as np

from trace_rank import high_first, ranking, ranks


class RankTraceTest(unittest.TestCase):
    def test_exact_tie_uses_block_end_and_half_pair_credit(self):
        y = np.array([True, False, True, False])
        high = np.array([True, True, False, False])
        scores = np.array([5., 5., 4., 1.])
        result = ranking(y, high, scores)
        self.assertAlmostEqual(result["ap"], (1/2 + 2/3) / 2)
        self.assertAlmostEqual(result["ap_high"], 1/4)
        self.assertAlmostEqual(result["ap_low"], 1/3)
        self.assertAlmostEqual(result["auroc_hh"], 1/8)
        self.assertAlmostEqual(result["auroc_hl"], 1/4)
        self.assertAlmostEqual(result["auroc_lh"], 0.)
        self.assertAlmostEqual(result["auroc_ll"], 1/4)
        self.assertAlmostEqual(result["auroc"], 5/8)

    def test_high_first_preserves_all_ties_and_lexicographic_order(self):
        high = np.array([False, True, True, True, False])
        response = np.array([1.e99, -1.e99, 2.5, 2.5, 2.5])
        order = high_first(high, response)
        start, end = ranks(order)
        np.testing.assert_array_equal(start, [4, 3, 1, 1, 5])
        np.testing.assert_array_equal(end, [4, 3, 2, 2, 5])

    def test_cross_band_interleaving_changes_only_cross_band_auroc_pairs(self):
        high = np.array([True, True, False, False])
        y = np.array([True, False, True, False])
        scores = np.array([3., 1., 4., 2.])
        actual = ranking(y, high, scores)
        priority = ranking(y, high, high_first(high, scores))
        self.assertEqual(actual["auroc_hh"], priority["auroc_hh"])
        self.assertEqual(actual["auroc_ll"], priority["auroc_ll"])
        self.assertNotEqual(actual["auroc_lh"], priority["auroc_lh"])

    def test_complete_tie_has_prevalence_ap(self):
        y = np.array([True, False, False, False])
        scores = np.zeros(4)
        result = ranking(y, np.ones(4, dtype=bool), scores)
        self.assertEqual(result["ap"], .25)
        self.assertEqual(result["auroc"], .5)
        self.assertEqual(result["ap_low"], 0.)
        start, end = ranks(scores)
        self.assertEqual(int((start <= 2).sum()), 4)
        self.assertEqual(int(end[0]), 4)

    def test_nonfinite_and_one_class_are_rejected(self):
        y = np.array([True, False])
        with self.assertRaisesRegex(ValueError, "invalid ranking"):
            ranking(y, y, np.array([0., np.nan]))
        with self.assertRaisesRegex(ValueError, "invalid ranking"):
            ranking(y | True, y, np.array([0., 1.]))


if __name__ == "__main__":
    unittest.main()
