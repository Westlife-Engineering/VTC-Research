"""E003 CPU-only support selection and coverage checks using synthetic grids."""

import json
import unittest

import numpy as np

from minimal import risk
from refs import coverage, plan, sizes, subset


def grid(matrix):
    return np.repeat(np.array(matrix, dtype=np.float32)[:, :, None], 576, axis=2)


def brute_order(d):
    """Try every candidate by rebuilding all leave-self-out costs, including selected images."""
    chosen = []

    def cost(s):
        total = 0.0
        for i in range(len(d)):
            other = [j for j in s if i != j]
            total += min_sum(d[i, other]) if other else 2 * 576
        return total

    def min_sum(rows):
        return np.min(rows, axis=0).sum(dtype=np.float64)

    while len(chosen) < len(d):
        remaining = [j for j in range(len(d)) if j not in chosen]
        chosen.append(min(remaining, key=lambda j: cost(chosen + [j])))
    return chosen


class ReferenceTest(unittest.TestCase):
    def test_random_order(self):
        d = grid(np.zeros((12, 12)))
        ids = [f"MVTec/toothbrush/{i}" for i in range(12)]
        p = plan(d, ids, "random")
        self.assertEqual(p.dtype, np.int64)
        np.testing.assert_array_equal(p, [3, 9, 10, 7, 6, 11, 4, 1, 8, 5, 2, 0])
        self.assertFalse(np.array_equal(p, plan(d, ids, "random", seed=43)))
        self.assertFalse(np.array_equal(p, plan(d, [f"VisA/cashew/{i}" for i in range(12)], "random")))
        np.testing.assert_array_equal(p, plan(d + 1, ids, "random", seed=42))

    def test_caps_and_original_order(self):
        self.assertEqual(sizes(32), (4, 8, 16, 32))
        self.assertEqual(sizes(12), (4, 8, 12))
        self.assertEqual(sizes(16), (4, 8, 16))
        self.assertEqual(sizes(3), (3,))
        d = grid([[0, 0.5, 1], [1, 0, 0.5], [0.25, 0.75, 0]])
        order = [2, 0, 1]
        ids, loo = subset(d, order, 2)
        np.testing.assert_array_equal(ids, [0, 2])
        np.testing.assert_array_equal(loo, np.repeat([[1], [0.25]], 576, axis=1))
        self.assertEqual(loo.dtype, np.float32)
        self.assertEqual(ids.dtype, np.int64)
        ids, loo = subset(d, order, 16)
        np.testing.assert_array_equal(ids, [0, 1, 2])
        np.testing.assert_array_equal(loo[:, 0], [0.5, 0.5, 0.25])

    def test_random_brute_force(self):
        rng = np.random.default_rng(42)
        for n in (2, 4, 7, 12):
            for _ in range(3):
                # Asymmetric distances and frequent ties test both reduction axes.
                d = rng.integers(0, 17, size=(n, n, 576)).astype(np.float32) / 8
                d[np.arange(n), np.arange(n)] = np.nan
                original = d.copy()
                order = plan(d, range(n), "cover")
                self.assertEqual(order.dtype, np.int64)
                np.testing.assert_array_equal(order, brute_order(d))
                prev = np.full((n, 576), 2.0)
                for size in range(2, n + 1):
                    ids, loo = subset(d, order, size)
                    expected = np.stack([d[i, ids[ids != i]].min(0) for i in range(n)])
                    np.testing.assert_array_equal(loo, expected[ids])
                    self.assertTrue(np.all(expected <= prev))
                    prev = expected
                np.testing.assert_array_equal(d, original)
                metrics = coverage(d, order, n)
                self.assertIsNone(metrics["omitted"])
                self.assertEqual(metrics["all"]["missed_cells"], 0)
                json.dumps(metrics, allow_nan=False)

    def test_singleton_cannot_cover_itself(self):
        # The fourth image is unlike all others. With self matches it gets
        # chosen second solely because it can reduce its own residual to zero.
        d = grid([[0, .1, .1, .7], [.1, 0, .1, .7], [.1, .1, 0, .7], [1, 1, 1, 0]])
        np.testing.assert_array_equal(plan(d, range(4), "cover"), [0, 1, 2, 3])
        naive = np.minimum(d[:, 0:1, :], d[:, 1:, :]).sum((0, 2), dtype=np.float64)
        self.assertEqual(naive.argmin() + 1, 3)
        d[np.arange(4), np.arange(4)] = np.inf
        np.testing.assert_array_equal(plan(d, range(4), "cover"), [0, 1, 2, 3])
        metrics = coverage(d, [0, 1, 2, 3], 3)
        self.assertEqual(metrics["omitted"]["mean_residual"], 1)
        self.assertEqual(metrics["omitted"]["mean_excess"], 0)
        self.assertAlmostEqual(metrics["by_reference"]["singleton_mean"][0], .4)

    def test_two_cells_hide_in_mean(self):
        d = grid(np.full((5, 5), .125))
        d[0, 1:4, :2] = 1
        m = coverage(d, range(5), 4)
        self.assertEqual(m["all"]["missed_cells"], 2)
        self.assertLess(m["all"]["mean_excess"], .001)
        self.assertEqual(m["all"]["p95_excess"], 0)
        self.assertEqual(m["by_query"]["second_excess"], [.875, 0, 0, 0, 0])
        self.assertEqual(m["by_reference"]["unique_best_cells"], [0, 0, 0, 0, 2])

    def test_risk_discretization(self):
        # Reference rows can have unchanged LOO maps while their empirical CDF changes.
        d = grid(np.repeat((np.arange(8) / 8)[:, None], 8, axis=1))
        _, small = subset(d, range(8), 4)
        _, full = subset(d, range(8), 8)
        np.testing.assert_array_equal(small, full[:4])
        a = [0.3, 0.3]
        self.assertEqual(risk(a, small[:, 0]), 3/4)
        self.assertEqual(risk(a, full[:, 0]), 3/8)

    def test_nested_full_bank(self):
        rng = np.random.default_rng(2026)
        d = rng.random((32, 32, 576), dtype=np.float32)
        ii = np.arange(32)
        d[ii, ii] = 0
        complete = []
        for method in ("random", "cover"):
            order = plan(d, ii, method)
            last = set()
            for size in sizes(len(d)):
                ids, loo = subset(d, order, size)
                self.assertTrue(last < set(ids))
                self.assertEqual(loo.shape, (size, 576))
                self.assertTrue((ids[:-1] < ids[1:]).all())
                last = set(ids)
            complete.append(loo)
        np.testing.assert_array_equal(complete[0], complete[1])
        np.testing.assert_array_equal(complete[0], np.stack([d[i, ii != i].min(0) for i in ii]))

    def test_full_ties(self):
        d = grid(np.full((4, 4), 2))
        order = plan(d, range(4), "cover")
        np.testing.assert_array_equal(order, range(4))
        self.assertEqual(coverage(d, order, 2)["by_reference"]["unique_best_cells"], [0] * 4)
        self.assertEqual(coverage(d[:2, :2], [1, 0], 2)["by_reference"]["unique_best_cells"], [576] * 2)

    def test_invalid(self):
        d = grid(np.zeros((4, 4)))
        for ids in ([1, 2, 3], [1, 1, 2, 3], ["", 1, 2, 3]):
            with self.assertRaises(ValueError):
                plan(d, ids, "random")
        with self.assertRaises(ValueError):
            plan(d, range(4), "other")
        for order in ([0, 0, 1, 2], [0, 1], [1, 2, 3, 4], [0.0, 1, 2, 3], [[1, 2], [0, 3]]):
            with self.assertRaises(ValueError):
                subset(d, order, 2)
        with self.assertRaises(ValueError):
            subset(d, range(4), 1)
        for bad in (d[0], d[:, :-1], d[:, :, :-1], d - 1, d + 3, d + np.nan):
            with self.assertRaises(ValueError):
                plan(bad, range(4), "cover")


if __name__ == "__main__":
    unittest.main()
