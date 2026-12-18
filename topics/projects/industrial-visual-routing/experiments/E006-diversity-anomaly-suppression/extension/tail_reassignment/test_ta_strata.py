"""Bounded CPU tests for the P28c stratum assignment, with the E006 runtime sourced."""

from collections import Counter
from itertools import product
import random
import unittest

import numpy as np

from ta_strata import assignments
import cp_frequency


def cohort(keys):
    return [dict(category=category, group_id=group_id) for category, group_id in keys]


class Strata(unittest.TestCase):
    def test_ties_cross_rank_boundaries_and_only_h_contributes_to_max(self):
        rows = cohort([('b', 'g1'), ('a', 'g3'), ('a', 'g1'), ('a', 'g2'), ('a', 'g1'),
                       ('a', 'g4'), ('a', 'g5'), ('a', 'g6'), ('a', 'g7'), ('a', 'g1'), ('c', 'g1')])
        h = np.arange(len(rows)) < 9
        actual = np.array([1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0], dtype=bool)
        risk = np.array([.9, .2, .01, .2, .1, .3, .4, .5, .6, 100., np.nan])
        expected = [(0, 4, 2, 3, 4, .1, .2), (1, 1, 0, 1, 0, .3, .3),
                    (2, 2, 1, 2, 2, .4, .5), (3, 1, 0, 1, 0, .6, .6)]
        for level in (0, 4):
            with self.subTest(level=level):
                routes, audit, movable = assignments(rows, h, actual, risk, level, 64, random.Random(42))
                fields = ('bin', 'H_images', 'U_images', 'H_groups', 'movable_images', 'risk_min', 'risk_max')
                self.assertEqual([tuple(row[key] for key in fields) for row in audit if row['product'] == 'a'],
                                 expected)
                self.assertEqual([row['product'] for row in audit], ['a', 'a', 'a', 'a', 'b'])
                np.testing.assert_array_equal(routes[0], actual)
                np.testing.assert_array_equal(routes[:, 2], routes[:, 4])
                np.testing.assert_array_equal(routes[:, [1, 2, 3, 4]].sum(1), 2)
                np.testing.assert_array_equal(routes[:, [6, 7]].sum(1), 1)
                self.assertFalse(routes[:, ~h].any())
                self.assertEqual(np.flatnonzero(movable).tolist(), [1, 2, 3, 4, 6, 7])

    def test_one_level_preserves_reference_assignments_and_rng(self):
        rows = cohort([('b', 'z'), ('a', 'z'), ('a', 'z'), ('a', 'a'), ('b', 'b'),
                       ('a', 'b'), ('b', 'a'), ('c', 'a'), ('b', 'z')])
        h = np.arange(len(rows)) != 7
        actual = np.array([0, 1, 1, 0, 1, 0, 0, 0, 0], dtype=bool)
        risk = np.array([1., 2., 5., 0., 9., 4., 3., 1., 4.])
        reference, stratified = random.Random(9), random.Random(9)
        old, _ = cp_frequency.assignments(rows, h, actual, 75, reference)
        new, _, _ = assignments(rows, h, actual, risk, 1, 75, stratified)
        np.testing.assert_array_equal(new, old)
        self.assertEqual(stratified.getstate(), reference.getstate())

    def test_exact_mobility_agrees_with_all_feasible_subsets(self):
        sizes = [2, 3, 5, 4, 1, 2]
        rows = cohort([('a', str(g)) for g, size in enumerate(sizes) for _ in range(size)])
        h = np.ones(len(rows), dtype=bool)
        risk = np.zeros(len(rows), dtype=np.float64)
        feasible = np.repeat(np.array(list(product((False, True), repeat=len(sizes)))), sizes, axis=1)
        for actual in feasible:
            same_frequency = feasible[feasible.sum(1) == actual.sum()]
            expected = (same_frequency != actual).any(0)
            routes, audit, movable = assignments(rows, h, actual, risk, 16, 0, random.Random(32))
            np.testing.assert_array_equal(routes, actual[None, :])
            np.testing.assert_array_equal(movable, expected)
            self.assertEqual(len(audit), 1)
            self.assertEqual(audit[0]['movable_images'], expected.sum())

    def test_weighted_group_subsets_are_sampled_uniformly(self):
        rows = cohort([('a', g) for g in ('group', 'group', 'x', 'y', 'z', 'frozen')])
        h = np.ones(len(rows), dtype=bool)
        actual = np.array([1, 1, 0, 0, 0, 1], dtype=bool)
        risk = np.array([.1, .1, .1, .1, .1, .2])
        routes, _, movable = assignments(rows, h, actual, risk, 0, 1000, random.Random(42))
        counts = Counter(tuple(np.flatnonzero(row)) for row in routes[1:])
        self.assertEqual(set(counts), {(0, 1, 5), (2, 3, 5), (2, 4, 5), (3, 4, 5)})
        self.assertTrue(all(180 < count < 320 for count in counts.values()))
        np.testing.assert_array_equal(movable, [True, True, True, True, True, False])

    def test_empty_h_has_no_strata_and_consumes_no_rng(self):
        rows = cohort([('a', 'x')])
        h = np.zeros(1, dtype=bool)
        rng = random.Random(42)
        initial_state = rng.getstate()
        routes, audit, movable = assignments(rows, h, h, np.array([np.nan]), 0, 4, rng)
        np.testing.assert_array_equal(routes, np.zeros((5, 1), dtype=bool))
        np.testing.assert_array_equal(movable, h)
        self.assertEqual(audit, [])
        self.assertEqual(rng.getstate(), initial_state)

    def test_invalid_group_eligibility_risk_and_level_are_rejected(self):
        rows = cohort([('a', 'x'), ('a', 'x')])
        h = np.ones(2, dtype=bool)
        split = np.array([True, False])
        risk = np.array([1., 2.])
        rng = random.Random(42)
        with self.assertRaisesRegex(ValueError, 'split W choice'):
            assignments(rows, h, split, risk, 1, 1, rng)
        with self.assertRaisesRegex(ValueError, 'mask eligibility'):
            assignments(rows, split, h, risk, 1, 1, rng)
        with self.assertRaisesRegex(ValueError, 'risk must be finite FP64'):
            assignments(rows, h, h, np.array([np.inf, 2.]), 1, 1, rng)
        with self.assertRaisesRegex(ValueError, 'risk level'):
            assignments(rows, h, h, risk, 3, 1, rng)


if __name__ == '__main__':
    unittest.main()
