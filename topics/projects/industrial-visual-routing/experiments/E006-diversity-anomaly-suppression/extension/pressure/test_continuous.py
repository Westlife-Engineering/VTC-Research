"""Independent synthetic checks for closure, strict gates and extra false positives."""
from fractions import Fraction
import math
import unittest

import numpy as np

from continuous import ap_numerator, bounds, exact_ap_flags, joined, pareto, pass_flags, pressure, summarize


def state(micro, fp, auc, ap):
    return [micro, fp, micro, auc, ap, 0.]


class ContinuousTests(unittest.TestCase):
    def test_union_matches_direct_interval_lookup(self):
        panels = (
            np.array([[1, *state(10, 1, .8, .8)], [4, *state(11, 2, .8, .8)],
                      [np.inf, *state(12, 3, .8, .8)]]),
            np.array([[2, *state(20, 1, .8, .8)], [4, *state(21, 2, .8, .8)],
                      [np.inf, *state(22, 3, .8, .8)]]),
            np.array([[1, *state(30, 1, .8, .8)], [3, *state(31, 2, .8, .8)],
                      [np.inf, *state(32, 3, .8, .8)]]),
        )
        grid, result = joined(panels)
        np.testing.assert_array_equal(grid, [1, 2, 3, 4, np.inf])
        for t, row in zip(grid, result, strict=True):
            expected = [next(step[1:] for step in table if t <= step[0]) for table in panels]
            np.testing.assert_array_equal(row, expected)

    def test_contiguous_ranges_and_infinite_width(self):
        grid = np.asarray([0., 1., 4., 6., np.inf])
        indices = np.asarray([0, 1, 1, 4])
        summary, regions = summarize(grid, np.array([False, True, True, False, True]), indices)
        self.assertEqual(regions, [(0., 4., 1, 2), (6., np.inf, 4, 4)])
        self.assertEqual(summary, dict(passing_states=3, passing_grid=3, regions=2, total_width='inf'))
        summary, regions = summarize(grid, np.array([True, False, False, False, False]), indices)
        self.assertEqual(regions, [(-np.inf, 0., 0, 0)])
        self.assertEqual(summary['total_width'], 'inf')
        summary, regions = summarize(grid, np.array([False, True, False, True, False]), indices)
        self.assertEqual(regions, [(0., 1., 1, 1), (4., 6., 3, 3)])
        self.assertEqual(summary['total_width'], 3.)

    def test_group_gate_is_the_conjunction_of_individual_gates(self):
        refs = np.array([[state(4, 3, .85, .7), state(3, 2, .82, .9)],
                         [state(7, 6, .86, .9), state(6, 5, .87, .8)],
                         [state(31, 0, .9, .7), state(41, 0, .9, .75)]])
        values = np.array([
            [state(5, 2, .85 - 5e-15, .1), state(8, 5, .87, .2), state(0, 10, .1, .76)],
            [state(4, 2, .85, .1), state(8, 5, .87, .2), state(50, 0, 1., .75)],
            [state(5, 3, .85, .1), state(8, 5, .87 - 2e-14, .2), state(50, 0, 1., .74)],
        ])
        outcome = pass_flags(values, bounds(refs))
        independent = [
            [all(x[0] > r[0] and x[1] <= r[1] and x[3] + 1e-14 >= r[3] for r in rs)
             if k < 2 else all(x[4] > r[4] for r in rs)
             for k, (x, rs) in enumerate(zip(v, refs, strict=True))]
            for v in values
        ]
        np.testing.assert_array_equal(outcome, independent)
        np.testing.assert_array_equal(outcome, [[True, True, True], [False, True, False], [False]*3])

    def test_exact_average_precision_uses_group_end_and_preserves_strict_ties(self):
        scores = np.array([9., 8., 8., 7., 2.])
        label = np.array([0, 1, 0, 1, 1])
        denominator = math.lcm(*range(1, len(scores) + 1))
        multiplier = [0, *(denominator // rank for rank in range(1, len(scores) + 1))]
        exact = ap_numerator(scores, label, multiplier)
        expected = (Fraction(1, 3) + Fraction(2, 4) + Fraction(3, 5)) / 3
        self.assertEqual(Fraction(exact, denominator * 3), expected)
        ap = float(expected)
        higher = np.nextafter(ap, np.inf)
        strict, weak = exact_ap_flags(np.array([0., np.inf]), np.array([higher, ap]),
                                     np.ones((len(scores), 1)), np.column_stack((scores, scores)),
                                     np.array([ap, ap]), [exact, exact - 1], label, multiplier,
                                     denominator * 3)
        np.testing.assert_array_equal(strict, [[False, True], [False, True]])
        np.testing.assert_array_equal(weak, [[True, True], [True, True]])

    def test_frontier_relaxes_fp_alone_when_strict(self):
        refs = np.array([[state(10, 5, .8, .8)], [state(20, 8, .8, .8)], [state(0, 0, .8, .8)]])
        values = np.array([
            [state(11, 7, .8, .8), state(21, 7, .8, .8), state(0, 0, .8, .81)],
            [state(11, 5, .8, .8), state(21, 9, .8, .8), state(0, 0, .8, .81)],
            [state(10, 4, .8, .8), state(20, 7, .8, .8), state(0, 0, .8, .8)],
            [state(11, 8, .8, .8), state(21, 10, .8, .8), state(0, 0, .8, .81)],
            [state(11, 5, .7, .8), state(21, 8, .8, .8), state(0, 0, .8, .81)],
        ])
        strict, excess = pressure(values, bounds(refs), True)
        weak, _ = pressure(values, bounds(refs), False)
        np.testing.assert_array_equal(strict, [True, True, False, True, False])
        np.testing.assert_array_equal(weak, [True, True, True, True, False])
        np.testing.assert_array_equal(excess[0], [2, -1])
        np.testing.assert_equal(pareto(np.maximum(excess[strict], 0)), [(0, 1), (2, 0)])
        np.testing.assert_equal(pareto(np.maximum(excess[weak], 0)), [(0, 0)])


if __name__ == '__main__':
    unittest.main()
