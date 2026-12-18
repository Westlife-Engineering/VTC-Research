"""Bounded tests for P28 frequency replay, run with the E006 runtime sourced."""

from collections import Counter
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import cp_frequency as cf


class GroupAssignments(unittest.TestCase):
    def test_weighted_group_sizes_can_trade_at_same_frequency(self):
        groups = {2: [[0, 1]], 1: [[2], [3], [4]]}
        draws = cf.choose_groups(groups, 2, 1000, random.Random(cf.SEED))
        counts = Counter(tuple(sorted(j for group in choice for j in group)) for choice in draws)
        self.assertEqual(set(counts), {(0, 1), (2, 3), (2, 4), (3, 4)})
        self.assertTrue(all(180 < count < 320 for count in counts.values()))

    def test_original_h_and_product_frequency_are_invariant(self):
        rows = [dict(category=cat, group_id=group) for cat, group in (
            ('a', 'x'), ('a', 'x'), ('a', 'y'), ('a', 'y'), ('a', 'z'),
            ('b', 'x'), ('b', 'y'), ('b', 'y'), ('c', 'q'))]
        h = np.array([1, 1, 1, 0, 1, 1, 1, 1, 0], dtype=bool)
        actual = np.array([1, 1, 0, 0, 0, 1, 0, 0, 0], dtype=bool)
        routes, audit = cf.assignments(rows, h, actual, 64, random.Random(cf.SEED))
        again, _ = cf.assignments(rows, h, actual, 64, random.Random(cf.SEED))
        np.testing.assert_array_equal(routes, again)
        np.testing.assert_array_equal(routes[0], actual)
        self.assertFalse(routes[:, ~h].any())
        self.assertTrue((routes[:, :5].sum(axis=1) == 2).all())
        self.assertTrue((routes[:, 5:8].sum(axis=1) == 1).all())
        np.testing.assert_array_equal(routes[:, 0], routes[:, 1])
        np.testing.assert_array_equal(routes[:, 6], routes[:, 7])
        self.assertTrue(routes[1:, 2].any())
        self.assertEqual([r['H_images'] for r in audit], [4, 3, 0])
        self.assertEqual([r['original_U_groups'] for r in audit], [1, 1, 0])

    def test_mixed_original_group_is_rejected(self):
        rows = [dict(category='a', group_id='x')] * 2
        with self.assertRaisesRegex(ValueError, 'split W choice'):
            cf.assignments(rows, np.ones(2, bool), np.array([True, False]), 1, random.Random(cf.SEED))


class Scoring(unittest.TestCase):
    def test_ap_numerators_resolve_a_floating_false_win(self):
        labels = np.array([0, 1, 2, 0], dtype=np.int8)
        a = [1., 0., 1., 0.]
        b = [0., 1., 1., 0.]
        c = [1., -1., 0., 1.]
        scores = np.asarray([a] * len(cf.REF) + [a, b, c]).T
        points = np.array([.5] * len(cf.REF) + [np.nextafter(.5, 1), 1., 5 / 12])
        bits, near = cf.strict_ap_bits(scores, labels, points)
        np.testing.assert_array_equal(bits, [0, cf.ALL_CONTROLS, 0])
        np.testing.assert_array_equal(near, [True, False, False])

    def test_G_differences_use_dataset_specific_protocol(self):
        quality = np.zeros((4, 3, len(cf.QUALITY)))
        quality[:, 0, [0, 1, 7, 8]] = [[1, 0, 0, -.2], [-1, 0, 0, .1], [0, 0, 0, 0], [1, 1, 0, 0]]
        delta, outcome = cf.versus_gate(cf.DS[0], quality)
        np.testing.assert_array_equal(delta, quality)
        np.testing.assert_array_equal(outcome[:, 0], np.eye(4, dtype=bool))
        _, outcome = cf.versus_gate(cf.K, quality)
        np.testing.assert_array_equal(outcome[:, 0].argmax(-1), [1, 0, 2, 2])
        np.testing.assert_array_equal(outcome[:, 2].argmax(-1), [2, 2, 2, 2])


class Evidence(unittest.TestCase):
    def test_score_reader_and_array_verifier(self):
        with TemporaryDirectory(prefix='p28-frequency-test-') as directory:
            path = Path(directory) / 'sample.npz'
            values = np.arange(259 * 64, dtype=np.float64).reshape(259, 64)
            labels = np.arange(259, dtype=np.int16)
            arrays = dict(cal=values, labels=labels)
            np.savez_compressed(path, **arrays)
            np.testing.assert_array_equal(cf.read_columns(path, 'cal', [60, 2, 13]), values[:, [60, 2, 13]])
            self.assertEqual(cf.archive(path, arrays, True), cf.hashfile(path))
            with self.assertRaisesRegex(ValueError, 'archive array changed.*labels'):
                cf.archive(path, dict(cal=values, labels=labels + 1), True)

    def test_CSV_summary_includes_the_observed_row_separately(self):
        flags = np.zeros((3, len(cf.ROLES), len(cf.FLAGS)), bool)
        against = np.zeros((3, len(cf.ROLES), len(cf.OUTCOMES)), bool)
        flags[:2, 0, 0] = True
        first = next(cf.summary('sample', cf.K, flags, against))
        self.assertEqual(first, dict(case='sample', dataset=cf.K, role='W', condition='raw',
                                     original=1, permuted=1, permutations=2, including_original=2))


if __name__ == '__main__':
    unittest.main()
