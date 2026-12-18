import unittest
from fractions import Fraction

import numpy as np

from oc_rank import axis, evaluate


def naive(scores, labels, num, den):
    """Walk the polygonal curve using exact fractions and no rank lookup."""
    normals = sum(label == 0 for label in labels)
    vertices = [(Fraction(0), 0)]
    for score in sorted(set(scores), reverse=True):
        hits = [label for value, label in zip(scores, labels) if value == score]
        x, y = vertices[-1]
        vertices.append((x + Fraction(hits.count(0), normals), y + hits.count(1)))
    out = []
    for p, q in zip(num, den):
        target = Fraction(int(p), int(q))
        values = [y for x, y in vertices if x == target]
        if not values:
            for (x0, y0), (x1, y1) in zip(vertices, vertices[1:]):
                if x0 < target < x1:
                    values.append(y0 + (target - x0) / (x1 - x0) * (y1 - y0))
                    break
        out.append((float(values[0]), float(values[-1])))
    return out


class OperatingCurveRank(unittest.TestCase):
    def test_axis_reduces_sorts_and_deduplicates(self):
        num, den = axis([4, 3, 2, 4], extra=[(2, 8), (6, 10), (0, 7), (17, 17)])
        self.assertEqual(
            list(zip(num, den)), [(0, 1), (1, 4), (1, 3), (1, 2), (3, 5), (2, 3), (3, 4), (1, 1)]
        )
        self.assertEqual(num.dtype, np.int64)
        self.assertEqual(den.dtype, np.int64)

    def test_ties_and_left_right_jumps(self):
        labels = [1, 0, 1, 2, 1, 1, 0, 1, 2]
        scores = [[9, 8, 8, 8, 7, 6, 5, 4, 4]]
        # c=0.5 lands on a jump between the two normals. Repeat that node
        # with an unreduced fraction and keep the caller's node order.
        num, den = [1, 0, 1, 2, 3, 1], [2, 1, 4, 4, 4, 1]
        result = evaluate(scores, labels, num, den)
        np.testing.assert_array_equal(result, [[[2, 4], [0, 1], [1.5, 1.5], [2, 4], [4, 4], [4, 5]]])
        self.assertEqual(result.dtype, np.float64)

    def test_actions_in_different_score_order(self):
        labels = [0, 0, 1, 1, 2]
        # Both actions put a micro above one normal. The first puts it before
        # that normal and the second puts it after it.
        scores = [[4, 1, 5, 0, 3], [5, 1, 4, 0, 3]]
        result = evaluate(scores, labels, [0, 1, 1], [1, 2, 1])
        np.testing.assert_array_equal(result, [[[0, 1], [1, 1], [1, 2]], [[0, 0], [0, 1], [1, 2]]])

    def test_exact_location_with_large_denominators(self):
        labels = [0, 1, 0]
        scores = [[3, 2, 1]]
        for large in (2**62 + 1, 10**100):
            num, den = axis([2], extra=[(large - 1, 2 * large), (large + 1, 2 * large)])
            np.testing.assert_array_equal(
                evaluate(scores, labels, num, den),
                [[[0, 0], [0, 0], [0, 1], [1, 1], [1, 1]]],
            )

    def test_zero_micro_and_empty_axes(self):
        np.testing.assert_array_equal(
            evaluate([[1, 2], [5, 0]], [0, 2], [0, 1], [1, 1]), np.zeros((2, 2, 2))
        )
        self.assertEqual(evaluate([[1, 2]], [0, 1], [], []).shape, (1, 0, 2))
        self.assertEqual(evaluate(np.empty((0, 2)), [0, 1], [1], [2]).shape, (0, 1, 2))

    def test_random_small_against_exact_polygon(self):
        rng = np.random.default_rng(8701)
        for n in range(1, 29):
            labels = rng.integers(0, 3, size=n)
            labels[0] = 0
            scores = rng.integers(-4, 5, size=(40, n)).astype(np.float64)
            num, den = axis([np.count_nonzero(labels == 0), 13], extra=[(1, 20), (27, 100)])
            expected = np.array([naive(row, labels, num, den) for row in scores])
            np.testing.assert_allclose(evaluate(scores, labels, num, den), expected, rtol=1e-15, atol=0)

    def test_matches_thresholds_metrics_at_five_percent(self):
        from thresholds import metrics

        rng = np.random.default_rng(92)
        for n_normal in (1, 7, 13, 19, 20, 21, 40, 121, 129):
            labels = np.array([0] * n_normal + [1] * 20 + [2] * 5)
            scores = rng.integers(0, 5, size=(60, len(labels))).astype(np.float64)
            scores[0] = np.linspace(len(labels), 0, len(labels))
            scores[0, n_normal] = (scores[0, 0] + scores[0, 1]) / 2
            expected = metrics(scores, np.zeros(len(scores)), labels)[:, -1]
            result = evaluate(scores, labels, [1, 3], [20, 60])
            np.testing.assert_allclose(result[:, 0, 1], expected, rtol=0, atol=3e-12)
            np.testing.assert_array_equal(result[:, 1, 1], result[:, 0, 1])
            if n_normal == 20:
                np.testing.assert_array_equal(result[0, 0], [0, 1])

    def test_invalid_inputs(self):
        for num, den in [([-1], [1]), ([2], [1]), ([0], [0]), ([0.5], [1]), ([1, 2], [3])]:
            with self.assertRaises((TypeError, ValueError)):
                evaluate([[0, 1]], [0, 1], num, den)
        with self.assertRaises(ValueError):
            evaluate([[0, 1]], [1, 2], [0], [1])
        with self.assertRaises(ValueError):
            evaluate([[0, np.nan]], [0, 1], [0], [1])


if __name__ == "__main__":
    unittest.main()
