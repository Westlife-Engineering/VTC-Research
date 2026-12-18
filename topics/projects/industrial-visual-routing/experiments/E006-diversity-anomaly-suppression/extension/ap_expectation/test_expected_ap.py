"""Synthetic checks. Run this file in the E006 runtime after building the kernel."""

import itertools
import math
import unittest

import numpy as np

from expected_ap import ExpectedAP, expected_ap


def realized_precision(scores, y):
    """Precision at each positive's own score, including every tied image."""
    above = scores[None, :] >= scores[y, None]
    return above[:, y].sum(axis=1) / above.sum(axis=1)


def enumerate_precision(scores, y, probs):
    n, _ = scores.shape
    choices = [np.flatnonzero(row) for row in probs]
    terms = [[] for _ in range(y.sum())]
    for selection in itertools.product(*choices):
        picked = (np.arange(n), selection)
        probability = math.prod(probs[picked])
        for column, precision in zip(terms, realized_precision(scores[picked], y)):
            column.append(probability * precision)
    return np.array([math.fsum(column) for column in terms])


def count_dp_precision(scores, y, probs):
    """Independent reference retaining the count distribution and its true-positive mass."""
    n = len(y)
    reference = []
    for i in np.flatnonzero(y):
        answer = 0.0
        for v in np.unique(scores[i, probs[i] > 0]):
            stay = np.sum(probs * (scores < v), axis=1)
            step = np.sum(probs * (scores >= v), axis=1)
            count = np.array([1.0])
            positives = np.array([0.0])
            for j in range(n):
                if i == j:
                    continue
                next_count = np.r_[count * stay[j], 0.0]
                next_count[1:] += count * step[j]
                next_positives = np.r_[positives * stay[j], 0.0]
                next_positives[1:] += (positives + y[j] * count) * step[j]
                count, positives = next_count, next_positives
            conditional = np.sum((count + positives) / np.arange(1, n + 1))
            answer += np.sum(probs[i, scores[i] == v]) * conditional
        reference.append(answer)
    return np.array(reference)


class ExpectedAPTests(unittest.TestCase):

    def check_precision(self, ap, precision, target, tolerance=5.0e-14):
        np.testing.assert_allclose(precision, target, atol=tolerance, rtol=0)
        self.assertAlmostEqual(ap, float(np.mean(target)), delta=tolerance)

    def test_small_enumeration_and_sort_reuse(self):
        rng = np.random.default_rng(11392)
        for n in range(2, 7):
            for k in range(2, 6):
                scores = rng.integers(-4, 4, (n, k)).astype(np.float64)
                scores[0, :2] = [-0.0, +0.0]
                y = rng.random(n) > 0.5
                y[:2] = [True, False]
                plan = ExpectedAP(scores, y)
                np.testing.assert_array_equal(plan.positive_indices, np.flatnonzero(y))
                for _ in range(2):
                    probs = rng.random((n, k))
                    probs[rng.random((n, k)) < 0.3] = 0.0
                    probs[:, 0] += 0.25
                    probs /= probs.sum(axis=1, keepdims=True)
                    target = enumerate_precision(scores, y, probs)
                    self.check_precision(*plan.evaluate(probs), target)
                    self.check_precision(*expected_ap(scores[:, ::-1], y, probs[:, ::-1]), target)

    def test_adjacent_fp64_scores_are_distinct(self):
        below = np.nextafter(1.0, 0.0)
        above = np.nextafter(1.0, 2.0)
        scores = np.array([[below, 1.0, above], [1.0, 1.0, 1.0]])
        probs = np.array([[0.25, 0.25, 0.5], [0.0, 1.0, 0.0]])
        self.check_precision(*expected_ap(scores, [True, False], probs), [0.75])

    def test_independent_count_dp(self):
        rng = np.random.default_rng(713)
        n, k = 34, 19
        scores = rng.integers(-32, 32, (n, k))
        probs = np.exp(rng.uniform(-60.0, 0.0, (n, k)))
        probs[rng.random((n, k)) < 0.2] = 0.0
        probs /= probs.sum(axis=1, keepdims=True)
        y = rng.random(n) > 0.6
        target = count_dp_precision(scores, y, probs)
        self.check_precision(*expected_ap(scores, y, probs), target)

    def test_large_deterministic_and_tied_distributions(self):
        rng = np.random.default_rng(499)
        n, k = 1004, 19
        y = np.arange(n) % 2 == 0
        y[1] = True
        scores = rng.integers(-300, 300, (n, k)).astype(np.float64)
        chosen = rng.integers(0, k, n)
        probs = np.zeros((n, k))
        probs[np.arange(n), chosen] = 1.0
        target = realized_precision(scores[np.arange(n), chosen], y)
        self.check_precision(*expected_ap(scores, y, probs), target)
        probs = rng.dirichlet(np.ones(k), size=n)
        scores[:] = 0.0
        self.check_precision(*expected_ap(scores, y, probs), np.full(y.sum(), y.mean()))

    def test_large_binomial_laws(self):
        n, k = 1004, 19
        scores = np.zeros((n, k))
        scores[:, 0] = 1.0
        y = np.arange(n) % 2 == 0
        plan = ExpectedAP(scores, y)
        probs = np.zeros((n, k))
        other_positive_rate = (y.sum() - 1) / (n - 1)
        for q in [0.0, 2.0**-45, 0.003, 0.5, 1.0 - 2.0**-45, 1.0]:
            probs[:, 0] = q
            probs[:, 1] = 1.0 - q
            if q == 0.0:
                reciprocal_count = 1.0
            elif q == 1.0:
                reciprocal_count = 1.0 / n
            else:
                reciprocal_count = -math.expm1(n * math.log1p(-q)) / (n * q)
            high = other_positive_rate + (1.0 - other_positive_rate) * reciprocal_count
            target = q * high + (1.0 - q) * y.mean()
            self.check_precision(*plan.evaluate(probs), np.full(y.sum(), target))

        y[:] = False
        y[0] = True
        scores[0, :] = 1.0
        probs[:, :2] = 0.5
        self.check_precision(*expected_ap(scores, y, probs), [2.0 / n])

    def test_large_distinct_scores_and_long_sweep(self):
        rng = np.random.default_rng(168)
        n, k = 1004, 19
        scores = rng.uniform(2.0, 3.0, (n, k))
        scores[:, -1] = rng.uniform(-3.0, -2.0, n)
        scores[0, :] = 1.0
        y = np.arange(n) == 0
        plan = ExpectedAP(scores, y)
        shares = rng.dirichlet(np.ones(k - 1), size=n)
        probs = np.empty((n, k))
        for q in [0.01, 0.5, 0.99]:
            probs[:, :-1] = q * shares
            probs[:, -1] = 1.0 - q
            probs[0, :] = 0.0
            probs[0, -1] = 1.0
            target = -math.expm1(n * math.log1p(-q)) / (n * q)
            self.check_precision(*plan.evaluate(probs), [target])

    def test_degenerate_labels_and_invalid_laws(self):
        scores = np.ones((2, 2))
        probs = np.full_like(scores, 0.5)
        ap, precision = expected_ap(scores, [False, False], probs)
        self.assertEqual(ap, 0.0)
        self.assertEqual(precision.size, 0)
        self.check_precision(*expected_ap(scores, [True, True], probs), [1.0, 1.0])
        plan = ExpectedAP(scores, [True, False])
        self.check_precision(*plan.evaluate(probs * (1.0 + 1.0e-12)), [0.5])
        with self.assertRaises(ValueError):
            plan.evaluate([[-1.0, 2.0], [0.5, 0.5]])
        with self.assertRaises(ValueError):
            plan.evaluate([[0.0, 0.0], [0.5, 0.5]])
        with self.assertRaises(ValueError):
            plan.evaluate([0.5, 0.5])
        with self.assertRaises(ValueError):
            ExpectedAP([[float("nan"), 1.0]], [True])


if __name__ == "__main__":
    unittest.main()
