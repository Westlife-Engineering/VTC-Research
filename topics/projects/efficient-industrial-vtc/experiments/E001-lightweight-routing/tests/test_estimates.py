import unittest

import numpy as np
from ivt.estimates import cluster_counts, paired_binary, paired_latency, weighted_quantiles


class Statistics(unittest.TestCase):
    def test_quantiles_against_expanded_samples(self):
        strata = ["a", "a", "b", "a", "b", "c"]
        weights = cluster_counts(strata, 423, 101)
        self.assertTrue((weights == cluster_counts(strata, 423, 101)).all())
        self.assertTrue((weights[:, [0, 1, 3]].sum(axis=1) == 3).all())
        self.assertTrue((weights[:, -1] == 1).all())
        owners = np.repeat(np.arange(6), [1, 3, 4, 5, 1, 6])
        x = np.random.default_rng(0).integers(1, 9, len(owners))
        q = [0, .05, .50, .75, .95, 1]
        draws = weighted_quantiles(x, owners, weights, q, batch=37)
        expected = np.array([np.quantile(np.repeat(x, w[owners]), q) for w in weights]).T
        np.testing.assert_allclose(draws, expected, atol=1e-13)

    def test_change_of_direction_and_endpoints(self):
        x = np.arange(1, 81) * 1.
        owners = np.repeat(np.arange(20), 4)
        w = cluster_counts(["x"]*20)
        row = paired_latency(x, x * .8, owners, w)
        self.assertAlmostEqual(row["speedup_hi"], 1.25)
        self.assertAlmostEqual(row["speedup_lo"], 1.25)
        self.assertEqual(row["point_10"], 1)
        self.assertEqual(row["tail_bound"], 1)
        self.assertEqual(row["ci_10"], 1)
        row = paired_latency(x, x / 1.1, owners, w)
        self.assertEqual(row["point_10"], 0)
        self.assertEqual(row["speed_evidence"], 1)
        row = paired_latency(x, x, owners, w)
        self.assertEqual(row["speed_evidence"], 0)

    def test_undefined_is_not_zero(self):
        w = cluster_counts(["x"]*4)
        self.assertEqual(paired_binary([None]*4, [None]*4, w), {"n": 0})
        row = paired_binary([1, 0, 1, 0], [1, 1, 0, 1], w)
        self.assertEqual((row["regained"], row["lost"], row["retention"]), (2, 1, .5))
        row = paired_binary([1, None, None, None], [1, None, None, None], w)
        self.assertGreater(row["empty_draws"], 0)
        self.assertNotIn("lo", row)
        with self.assertRaises(AssertionError):
            paired_binary([1, 1, 1, 0], [None, 1, 1, 0], w)
