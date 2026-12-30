"""Synthetic checks for the D6.7 alarm decomposition."""
import unittest
import numpy as np

from e002.inc_bank_allocation import curve, local_counts, refit_thresholds
from e002.inc_stats import bootstrap, refit


class AllocationTests(unittest.TestCase):
    def test_boundary_ties(self):
        hits, split = curve([8., 6., 6.], [6., 4., 1.])
        np.testing.assert_allclose(hits, [0, 1, 1+2/3, 1+4/3, 3, 3, 3])
        np.testing.assert_array_equal(split, [0, 0, 1, 1, 0, 0, 0])
        with self.assertRaises(ValueError):
            curve([np.nan], [1.])

    def test_crossed_arms_and_strict_threshold(self):
        v = np.array([[4., 2.], [1., 0.]])
        n = np.array([[2., 0.], [3., 2.]])
        values, row = local_counts(v, n, np.array([[2., 4., -1.], [1., 3., -1.]]))
        self.assertEqual((row["K_core"], row["K_bank"], row["split_core_at_bank"]), (1, 2, 1))
        hit, fp = values["hit"], values["fp"]
        np.testing.assert_allclose(hit["ordering"], [-1.25, 0, 0])
        np.testing.assert_allclose(hit["allocation"], [.25, 0, 0])
        np.testing.assert_allclose(fp["ordering"], [1.25, 0, 0])
        np.testing.assert_allclose(fp["allocation"], [.75, 0, 0])

    def test_repeated_products_match_refit(self):
        rng = np.random.default_rng(23)
        g = np.repeat(np.arange(4), 9)
        v, n = rng.integers(-4, 7, (2, len(g)))
        w = bootstrap(4, 60, 42)
        expected = refit(v, n, g, w)
        counts = {key:np.zeros(len(w)) for key in expected}
        for p in range(4):
            for a, t in refit_thresholds(n, g, p, w).items():
                for key, x in (("hit", v), ("fp", n)):
                    counts[key+str(a)] += w[:, p]*(x[g == p, None] > t).sum(0)
        for key in expected:
            np.testing.assert_allclose(counts[key]/len(g), expected[key])


if __name__ == "__main__":
    unittest.main()
