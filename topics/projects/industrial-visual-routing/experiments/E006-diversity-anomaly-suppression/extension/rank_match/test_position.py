"""Synthetic checks for P15e. Tests only read the compiled P15d kernel."""
import itertools
import math
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.metrics import average_precision_score

import position as study
from expected_ap import ExpectedAP


def oracle(scores, positive, probabilities):
    values = []
    n, width = scores.shape
    for choice in itertools.product(range(width), repeat=n):
        index = np.arange(n), choice
        probability = math.prod(probabilities[index])
        values.append(probability * average_precision_score(positive, scores[index]))
    return math.fsum(values)


class PositionTests(unittest.TestCase):

    def test_midrank_exact_ties_and_float64_neighbors(self):
        score = np.array([3., 1., 1., 1., 2., 5., 5., np.nextafter(5., 6.), 1., 1.])
        truth = np.array([0, 0, 0, 0, 0, 1, 1, 1, 2, 2])
        rank, band = study.strata(score, truth)
        np.testing.assert_array_equal(rank, [5., 2., 2., 2., 4., 1.5, 1.5, 3., 1.5, 1.5])
        np.testing.assert_array_equal(band[0], np.zeros(len(score)))
        np.testing.assert_array_equal(band[2], [3, 1, 1, 1, 2, 1, 1, 3, 2, 2])
        np.testing.assert_array_equal(band[-1], [2, 0, 0, 0, 1, 0, 0, 1, 0, 0])
        with self.assertRaises(ValueError):
            study.strata(score.astype(np.float32), truth)

    def test_shuffle_keeps_counts_and_locked_rows(self):
        high = np.array([True, False, True, False, True, True, False])
        allow = np.array([True, True, False, True, True, True, False])
        groups = study.classes(np.array([0, 0, 0, 1, 1, 2, 2]),
                               np.zeros(len(high)), allow)
        masks = study.last.shuffle(high, groups, [7, 15, 5, 0])
        study.validate_masks(masks, high, groups, study.LIMIT)
        want = set()
        for normal_flipped, anomaly_flipped in itertools.product((False, True), repeat=2):
            candidate = high.copy()
            if normal_flipped:
                candidate[:2] = candidate[:2][::-1]
            if anomaly_flipped:
                candidate[3:5] = candidate[3:5][::-1]
            want.add(tuple(candidate))
        self.assertEqual(set(map(tuple, masks)), want)
        changed = masks[:2].copy()
        changed[1, 2] = not high[2]
        with self.assertRaises(ValueError):
            study.validate_masks(changed, high, groups, len(changed))

    def test_masks_at_all_three_sides_share_each_assignment(self):
        high = np.array([1, 1, 0, 0, 1, 0, 1, 0, 0], bool)
        normal = np.array([1, 0, 1, 0, 1, 0, 1, 0, 1], bool)
        masks = np.stack([high, ~high, np.roll(high, 1)])[None]
        packed = study.pack_sides(masks, normal)
        actual = np.unpackbits(packed, axis=-1, count=len(high)).astype(bool)
        self.assertEqual(actual.shape, (1, 3, 3, len(high)))
        np.testing.assert_array_equal(actual[:, :, 0], np.where(normal, masks, high))
        np.testing.assert_array_equal(actual[:, :, 1], np.where(normal, high, masks))
        np.testing.assert_array_equal(actual[:, :, 2], masks)
        np.testing.assert_array_equal(actual[:, 0], np.broadcast_to(high, (1, 3, len(high))))

    def test_direction_and_interaction_against_exhaustive_ap(self):
        y = np.array([False, False, True, True, False])
        high = np.array([True, False, True, False, True])
        swapped = np.array([False, True, False, True, True])
        both = np.stack((high, swapped))
        sides = np.unpackbits(study.pack_sides(both[None], ~y), axis=-1, count=len(y)).astype(bool)
        score = np.array([[0., 1.], [1., 2.], [1., 3.], [2., 0.], [.5, 2.5]])
        endpoint_scores = (score, -score, score[:, ::-1])
        plus = np.array([[.7, .3], [.3, .7], [.4, .6], [.1, .9], [.8, .2]])
        bank = (None, plus, 1. - plus)
        plans = [ExpectedAP(values, y) for values in endpoint_scores]
        real = np.empty((1, 2, 3, 3, 2))
        expected = np.empty_like(real)
        for d, side in np.ndindex(2, 3):
            mask = sides[0, d, side]
            real[0, d, side] = study.integrate(plans, bank, mask)
            law_forward = np.where(mask[:, None], bank[1], bank[2])
            law_reverse = np.where(mask[:, None], bank[2], bank[1])
            for k, values in enumerate(endpoint_scores):
                expected[0, d, side, k] = [oracle(values, y, law)
                                          for law in (law_forward, law_reverse)]
        study.check_anchor(real, expected)
        want = expected[..., 0] - expected[..., 1]
        cross = want[0, 1, 2] - want[0, 1, 0] - want[0, 1, 1] + want[0, 0, 2]
        actual = study.interaction(real)
        np.testing.assert_allclose(actual[:, :, :3], want, atol=1.e-14, rtol=0)
        np.testing.assert_allclose(actual[0, 1, 3], cross, atol=1.e-14, rtol=0)
        self.assertGreater(np.max(np.abs(cross)), .002)
        np.testing.assert_array_equal(actual[0, 0, 3], np.zeros(3))

    def test_counts_expose_empty_tied_and_locked_cells(self):
        score = np.array([0., 0., 1., 1., 2., 2.])
        truth = np.array([0, 0, 0, 0, 2, 2])
        high = np.array([True, False, True, True, False, True])
        allow = np.array([True, True, True, True, True, False])
        _, bands = study.strata(score, truth)
        masks = np.tile(high, (len(study.LEVELS), 2, 1))
        masks[-1, 1, :2] = high[:2][::-1]
        cells = list(study.support(truth, bands, high, allow, masks, score))
        by_cell = {(c['level'], c['truth'], c['bin']): c for c in cells}
        mixed, pure = (by_cell['exact', 'normal', i] for i in range(2))
        self.assertEqual((mixed['exchangeable'], mixed['expected_changed'], mixed['sampled_changed']),
                         (2, 1., 2.))
        self.assertEqual((pure['eligible'], pure['exchangeable'], pure['expected_changed']), (2, 0, 0.))
        locked = by_cell['exact', 'other', 0]
        self.assertEqual((locked['high'], locked['eligible_high'], locked['locked']), (1, 0, 1))
        self.assertEqual(by_cell[8, 'micro', 0]['rows'], 0)
        counts = list(study.count_rows('mock', 'widget', cells, 1))
        self.assertEqual(len(counts), 25)
        coverage = study.coverage_for(cells)
        self.assertEqual((coverage['exact', 'both'], coverage['exact', 'interaction']), (2, 0))

    def test_centered_tail_family_and_ties(self):
        values = np.zeros((5, 4, 4, 3))
        values[0, :, 0, 0] = [.3, -.1, -.1, -.1]
        values[4, :, 3, 2] = [0., .3, -.3, 0.]
        summary = []
        coverage = dict.fromkeys(itertools.product(study.LEVELS, study.SIDES), 1)
        center, maximum = study.summarize('mock', 'ALL', values, summary, coverage)
        self.assertEqual(len(summary), 60)
        np.testing.assert_allclose(center, np.zeros((5, 4, 3)), atol=1.e-15)
        np.testing.assert_allclose(maximum, [.3, .3, .3, .1], atol=1.e-15)
        self.assertEqual((summary[0]['tail_count'], summary[0]['joint_count']), (1, 3))
        self.assertEqual((summary[0]['tail'], summary[0]['joint_tail']), (.25, .75))
        self.assertAlmostEqual(summary[0]['gap'], .4)

    def test_collect_fork_reassembles_paired_results(self):
        truth = np.array([0, 0, 1, 1, 0])
        high = np.array([True, False, True, False, True])
        allow = np.array([True, True, True, True, False])
        score = np.array([0., 0., 1., 1., 2.])
        endpoints = np.array([[0., 1.], [1., 2.], [1., 3.], [2., 0.], [.5, 2.5]])
        plans = [ExpectedAP(s, truth > 0) for s in (endpoints, -endpoints, endpoints[:, ::-1])]
        plus = np.array([[.7, .3], [.3, .7], [.4, .6], [.1, .9], [.8, .2]])
        bank = (None, plus, 1. - plus)
        groups = np.where(allow, truth, -1)
        old = study.last.shuffle(high, groups, [7, 15, 5, 0])
        unique, inverse = np.unique(old, axis=0, return_inverse=True)
        anchor = np.stack([study.integrate(plans, bank, mask) for mask in unique])[inverse]
        loaded = (0, plans, bank, old, anchor, truth, high, allow, score, 'mock')
        arrays = {}

        def store(path, array, verify):
            self.assertTrue(verify)
            arrays[path.name] = array.copy()
            return {}

        with patch.object(study, 'source_data', return_value=[('mock', loaded)]), \
                patch.object(study, 'save_array', side_effect=store):
            tables, files, _ = study.collect('KSDD2', Path('.'), {}, workers=2, verify=True)
        np.testing.assert_array_equal(arrays['masks-mock.npy'][0], old)
        np.testing.assert_allclose(arrays['ap-mock.npy'][0, :, 2], anchor, atol=1.e-12, rtol=0.)
        np.testing.assert_array_equal(arrays['delta-mock.npy'], arrays['delta-ALL.npy'])
        np.testing.assert_array_equal(arrays['delta-mock.npy'][:, 0, 3], np.zeros((5, 3)))
        self.assertEqual(len(tables['summary']), 120)
        self.assertEqual(set(arrays), set(files))


if __name__ == '__main__':
    unittest.main()
