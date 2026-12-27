"""Independent CPU checks for the E003 minimal selector (requires minimal.so)."""

from fractions import Fraction
import unittest

import numpy as np

import minimal


def reference(A, distance, r, k, mode):
    """Recompute distances from the entire prefix and ranks from scratch."""
    a = np.asarray(A, dtype=np.float32)
    d = np.asarray(distance, dtype=np.float32)
    if mode == "mean":
        off = d[~np.eye(len(a), dtype=bool)].reshape(len(a), -1)
        mean = off.mean(axis=1, dtype=np.float64)
    chosen = [int(a.argmax())]
    weight = Fraction(r)
    p, q = weight.numerator, weight.denominator
    available = np.ones(len(a), dtype=bool)

    def midranks(x):
        ordered = np.sort(x)
        return ordered.searchsorted(x, "left") + ordered.searchsorted(x, "right") - 1

    while len(chosen) < k:
        available[chosen[-1]] = False
        ids = np.flatnonzero(available)
        values = mean[ids] if mode == "mean" else d[chosen][:, ids].min(axis=0)
        score = p * midranks(a[ids]) + (q - p) * midranks(values)
        if mode != "update":
            chosen.extend(ids[np.argsort(-score, kind="stable")][:k - 1])
            break
        chosen.append(int(ids[score.argmax()]))
    return np.asarray(chosen)


class MinimalTest(unittest.TestCase):
    def test_risk(self):
        ref = [0.2, 0.3, 0.3, 0.3]
        # The second maximum counts tied maxima as distinct cells.
        self.assertEqual(minimal.risk([1, 0, 0], ref), 0)
        self.assertEqual(minimal.risk([1, 1, 0], ref), 1)
        self.assertEqual(minimal.risk([0.3, 0.3, 0], ref), 5/8)
        self.assertEqual(minimal.risk([0.2, 0.6, 0], ref), 1/8)
        self.assertEqual(minimal.risk([0.25, 0.6, 0], ref), 1/4)
        self.assertEqual(minimal.fixed_r(ref), 5/8)
        self.assertEqual(minimal.fixed_r([2, 1, 1, 0, 2, 2]), 13/24)
        self.assertEqual(minimal.fixed_r([2, 1, 3, 0]), 0.5)
        self.assertEqual(minimal.fixed_r([1, 1, 1]), 0.5)

    def test_tied_loo_samples(self):
        rng = np.random.default_rng(42)
        for m in range(2, 32):
            loo = rng.integers(0, 4, (m, 7))
            ref = [sorted(a)[-2] for a in loo]
            ranks = []
            for a, value in zip(loo, ref):
                # Half a unit for each tie and a full unit for each lesser score.
                rank = sum(int(x < value) + int(x <= value) for x in ref)
                self.assertEqual(minimal.risk(a, ref), rank / (2 * m))
                ranks.append(rank)
            self.assertEqual(minimal.fixed_r(ref), float(np.median(ranks) / (2 * m)))

    def test_all_small_score_boundaries(self):
        # Positive A advantage vs D deficit across all doubled ranks on a small grid.
        n = 16
        for a in range(1, 2 * n):
            for d in range(1, 2 * n):
                tie = d / (a + d)
                for r, expected in ((tie, 0), (np.nextafter(tie, 1), 1), (np.nextafter(tie, 0), -1)):
                    wa, wd = minimal._weights(r, n)
                    delta = wa * a - wd * d
                    self.assertEqual((delta > 0) - (delta < 0), expected)

    def test_shuffled(self):
        risks = [0, 1/6, 1/6, 1/2, 1, 1]
        a = minimal.shuffled_r(risks, seed=42)
        np.testing.assert_array_equal(a, minimal.shuffled_r(risks))
        np.testing.assert_array_equal(np.sort(a), risks)
        self.assertFalse(np.array_equal(a, risks))
        np.testing.assert_array_equal(minimal.shuffled_r([0.5]), [0.5])

    def test_close_ties(self):
        # After normalization, floating weighted sums can pick 2 over 1 (1/2)
        # or 6 over 4 (1/3), despite exact equal scores at the maximum.
        for r, row, winner in [(1/2, [0, 5, 4, 3, 2, 1], 1), (1/3, [0, 1, 2, 3, 6, 4, 5], 4)]:
            n = len(row) + 1
            a = np.arange(n)
            d = np.zeros((n, n))
            d[-1, :-1] = d[:-1, -1] = np.array(row) / n
            for mode in ("update", "frozen"):
                for x, second in [(r, winner), (np.nextafter(r, 0), winner),
                                  (np.nextafter(r, 1), n - 2)]:
                    order = minimal.select(a, d, x, 2, mode)
                    np.testing.assert_array_equal(order, [n - 1, second])

    def test_decisions_diverge(self):
        a = [5, 4, 3, 2, 1]
        d = np.array([[0, 5, 3, 8, 7], [5, 0, 5, 2, 1], [3, 5, 0, 3, 2],
                      [8, 2, 3, 0, 7], [7, 1, 2, 7, 0]]) / 10
        for mode, expected in (("update", [0, 1, 2]), ("frozen", [0, 1, 3]), ("mean", [0, 3, 1])):
            np.testing.assert_array_equal(minimal.select(a, d, 0.5, 3, mode), expected)
        np.fill_diagonal(d, np.arange(len(a)) / 3)
        np.testing.assert_array_equal(minimal.select(a, d, 0.5, 3, "mean"), [0, 3, 1])

    def test_all_tied(self):
        for mode in ("update", "frozen", "mean"):
            for r in (0, 1/3, 0.5, 1):
                for k in (1, 2, 7):
                    order = minimal.select(np.ones(7), np.zeros((7, 7)), r, k, mode)
                    np.testing.assert_array_equal(order, np.arange(k))

    def check_all_modes(self, a, d, r, k):
        for mode in ("update", "frozen", "mean"):
            order = minimal.select(a, d, float(r), k, mode)
            self.assertEqual(order.dtype, np.int64)
            self.assertEqual(len(set(order)), k)
            np.testing.assert_array_equal(order, reference(a, d, r, k, mode))

    def test_randomized(self):
        rng = np.random.default_rng(42)
        for n in (2, 3, 5, 17, 43):
            for q in (1, 2, 3, 7, 16):
                for p in range(q + 1):
                    a = rng.integers(0, 5, n)[::-1]
                    # Deliberately asymmetric to pin selected-row orientation.
                    d = rng.integers(0, 11, (n, n)).T / 5
                    self.check_all_modes(a, d, Fraction(p, q), n)

    def test_full_grid(self):
        rng = np.random.default_rng(1701)
        x = rng.standard_normal((576, 64)).astype(np.float32)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        d = 1 - np.clip(x @ x.T, -1, 1)
        a = rng.random(576).astype(np.float32)
        self.check_all_modes(a, d, Fraction(11, 16), 192)
        self.check_all_modes(a.round(2), d.round(2), Fraction(1, 2), 72)

    def test_invalid(self):
        for invalid in ([], [0], [np.nan, 1], [[1, 2]]):
            with self.assertRaises(ValueError):
                minimal.risk(invalid, [1, 2])
            with self.assertRaises(ValueError):
                minimal.fixed_r(invalid)
        for invalid in (-0.1, 1.1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                minimal.shuffled_r([0.5, invalid])
            with self.assertRaises(ValueError):
                minimal.select([1, 2], np.zeros((2, 2)), invalid, k=2)
        for matrix in (np.zeros((2, 1)), [[0, np.nan], [1, 0]], np.full((2, 2), 3)):
            with self.assertRaises(ValueError):
                minimal.select([1, 2], matrix, 0.5, k=2)
        for k, mode in ((0, "mean"), (3, "update"), (1, "other")):
            with self.assertRaises(ValueError):
                minimal.select([1, 2], np.zeros((2, 2)), 0.5, k, mode)


if __name__ == "__main__":
    unittest.main()
