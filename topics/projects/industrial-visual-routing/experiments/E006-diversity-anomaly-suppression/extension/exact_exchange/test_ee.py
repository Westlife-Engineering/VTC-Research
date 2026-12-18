"""Check P21f indexing, score reconstruction, conditions and report accounting."""
import unittest

import numpy as np

import ee_compute as ee
from ee_report import Counts, Interventions, bitrows, image_support, support
from high_metrics import rounded
from test_ss_rank import _reference


class ExactExchangeTest(unittest.TestCase):
    def setUp(self):
        self.truth = np.repeat(np.arange(3), 4)
        self.gate = np.tile((True, False, True, False), 3)
        self.singleton = np.ones(len(self.truth), dtype=bool)
        self.singleton[2] = False
        self.ap192 = np.array([.1, .1, .9, .100001, .2, .4, .7, .8, .3, .3, .6, .6])
        self.ranks, self.bands = ee.ts.rank.strata(self.ap192, self.truth)
        self.index, self.match = ee.assignments(self.truth, self.gate, self.singleton,
                                                self.bands, self.ap192)

    def test_index_complete_and_exact_before_rounding(self):
        reference = [(-1, -1)]
        for k in range(len(ee.TRUTH)):
            eligible = (self.truth == k) & self.singleton
            reference.extend((a, b) for a in np.flatnonzero(eligible & self.gate)
                             for b in np.flatnonzero(eligible & ~self.gate))
        np.testing.assert_array_equal(self.index, reference)
        np.testing.assert_array_equal(self.match[1:3, -1], [True, False])
        self.assertEqual(rounded(self.ap192[[0, 3]])[0], rounded(self.ap192[[0, 3]])[1])
        self.assertTrue(self.match[:, 0].all())
        self.assertTrue(np.all(~self.match[:, 1:] | self.match[:, :-1]))

    def test_assignment_preserves_image_and_truth_counts(self):
        mask = ee.masks(self.gate, self.index)
        np.testing.assert_array_equal(mask[0], self.gate)
        np.testing.assert_array_equal((mask[1:] != self.gate).sum(-1), 2)
        for label in range(len(ee.TRUTH)):
            subset = self.truth == label
            np.testing.assert_array_equal(mask[:, subset].sum(-1), self.gate[subset].sum())
        np.testing.assert_array_equal(mask[:, ~self.singleton], True)
        for j, (high, low) in enumerate(self.index[1:], 1):
            self.assertFalse(mask[j, high])
            self.assertTrue(mask[j, low])

    def test_native_metrics_and_pairs_by_independent_enumeration(self):
        y = self.truth > 0
        lo = np.array([.9, .1, .2, .33, .1, .1, .5, .2, .4, .9, .43, .1])
        hi = np.array([.6, .1, .2, .37, .34, .2, .5, .2, .45, .1, .53, .1])
        both = ee.masks(self.gate, self.index)
        lower = np.stack((lo, rounded(lo)))
        upper = np.stack((hi, rounded(hi)))
        values, pairs = ee.evaluate(y, lower, upper, self.gate, self.index)
        for mode in range(2):
            expected, pair = _reference(y, lower[mode], upper[mode], both)
            np.testing.assert_allclose(values[:, mode], expected, atol=2e-15, rtol=0)
            np.testing.assert_allclose(pairs[:, mode], pair, atol=2e-15, rtol=0)
        z = ee.contrasts(values, pairs)
        flags = ee.se.flags(z)
        np.testing.assert_array_equal(flags[:, 4],
                                      (z[..., :6] > ee.ss.TOL).all(axis=(1, 2)))
        np.testing.assert_allclose(z[..., 8:12].sum(-1), z[..., 6], atol=2e-15, rtol=0)
        np.testing.assert_allclose(z[..., 12:16].sum(-1), z[..., 7], atol=2e-15, rtol=0)

    def test_other_only_condition_and_draw_identity(self):
        old = np.broadcast_to(self.gate, (2, 3, 5, len(self.truth))).copy()
        positive = ee.ss.MOVES.index('positive')
        old[:, positive, 1, [4, 5]] ^= True
        old[0, positive, 2, [8, 9]] ^= True
        old[1, positive, 3, [8, 9, 10, 11]] ^= True
        old[0, positive, 4, [6, 7, 8, 9]] ^= True
        keys, counts = ee.conditional_draws(self.gate, old, self.truth)
        np.testing.assert_array_equal(keys, [[0, 2], [0, 3], [1, 2], [1, 3], [1, 4]])
        np.testing.assert_array_equal(counts, [1, 0, 0, 2, 0])

    def test_unchanged_counts_can_hide_replaced_winners(self):
        flags = np.array([[[True], [False], [True]],
                          [[False], [True], [True]],
                          [[True], [True], [False]]])
        counts = Counts(flags, flags[:, 0])
        np.testing.assert_array_equal(counts.base, [2])
        np.testing.assert_array_equal(counts.net[:, 0], [0, 0, 0])
        np.testing.assert_array_equal(counts.retained[:, 0], [2, 1, 1])
        c = counts.summarize(np.array([1, 2]), 0)
        self.assertEqual((c['equal_count'], c['unchanged_roster'], c['equal_count_turnover']), (2, 0, 2))
        masks = bitrows(flags[:, :, 0], flags[:, 0, 0])
        self.assertEqual([int(x[1, 0]) for x in masks], [0b110, 0b001, 0b010])
        absent = counts.summarize(np.array([], dtype=int), 0)
        self.assertEqual(absent['maximum'], '')
        self.assertEqual(absent['all_original_preserved'], 0)

    def test_same_rank_cells_include_zero_opponents(self):
        arrays = dict(assignment=self.index, matching=self.match, truth=self.truth,
                      bands=self.bands, ap192=self.ap192)
        design = Interventions(arrays, np.arange(len(self.index)))
        selection = design.select()
        self.assertEqual(len(selection[0, 'all_truth']), len(self.index) - 1)
        self.assertEqual(len(selection[4, 'micro']), 0)
        exact = list(design.strata(4, 'micro', selection[4, 'micro']))
        self.assertEqual(len(exact), 4)
        self.assertTrue(all(len(ids) == 0 for _, ids, _, _ in exact))
        self.assertEqual(support(0, 0, 0), 'undetermined_zero')
        self.assertEqual(support(5, 1, 5), 'undetermined_sparse')
        self.assertEqual(image_support(1), 'undetermined_sparse')
        self.assertEqual(support(4, 2, 2), 'descriptive')


if __name__ == '__main__':
    unittest.main()
