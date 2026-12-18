"""Focused checks for four-source P28c attribution from the saved replay."""
import unittest

import numpy as np

from ta_breakdown import (PATH_FIELDS, SINGLE_FIELDS, csr_effects, micro_paths,
                          one_image_effects, one_replacement_cuts, rank_contributions, single_stats)


class BreakdownTests(unittest.TestCase):
    def test_three_class_average_shares_pair_and_triple_interactions(self):
        def metric(s):
            n, m, o = (int(bool(s & (1 << k))) for k in (1, 2, 3))
            return .1 + .06 * n - .09 * m + .03 * o + .12 * n * m - .06 * n * m * o

        values = np.array([[metric(s) for s in range(16)]])
        np.testing.assert_allclose(rank_contributions(values), [[.10, -.05, .01]], rtol=0, atol=1e-15)
        values[0, 3] += .01
        with self.assertRaises(Exception):
            rank_contributions(values)

    def test_calibration_replacement_matches_literal_resorting_with_ties(self):
        random = np.random.default_rng(43)
        for n in (1, 2, 19, 20, 21, 39, 40, 121):
            for _ in range(20):
                old = random.integers(0, 5, n)
                new = random.integers(0, 5, n)
                k = (95 * n + 99) // 100 - 1
                expected = []
                for i, score in enumerate(new):
                    copy = old.copy()
                    copy[i] = score
                    expected.append(np.sort(copy)[k])
                np.testing.assert_array_equal(one_replacement_cuts(old, new), expected)

    def test_single_image_throws_no_other_product_or_image_into_counterfactual(self):
        c_product = np.array([0, 1, 0, 1])
        q_product = np.array([1, 0, 0, 1, 1])
        cal_w = np.array([[3, 6, 1, 2], [4, 2, 3, 5]])
        cal_g = np.array([[1, 2, 2, 4], [0, 3, 2, 5]])
        test_g = np.array([[3, 2, 3, 4, 6], [4, 0, 3, 5, 6]])
        test_w = np.array([[6, 1, 3, 2, 7], [5, 2, 4, 5, 7]])
        cuts = np.stack([np.stack([a[:, c_product == j].max(1) for j in range(2)], axis=1)
                         for a in (cal_g, cal_w)], axis=1)
        calibration, test = one_image_effects(cal_g, cal_w, test_g, test_w, cuts, c_product, q_product)
        for i in range(len(cal_g)):
            for s, scores in enumerate((test_g[i], test_w[i])):
                original = (scores > cuts[i, 1, q_product]).sum()
                for j in range(len(c_product)):
                    copy = cal_w[i].copy()
                    copy[j] = cal_g[i, j]
                    recalibrated = np.stack([copy[c_product == k].max() for k in range(2)])
                    before, after = original, (scores > recalibrated[q_product]).sum()
                    self.assertEqual(calibration[i, s, j], after - before)
            for source in range(2):
                cutoff = cuts[i, source, q_product]
                for j in range(len(q_product)):
                    copy = test_w[i].copy()
                    copy[j] = test_g[i, j]
                    self.assertEqual(test[i, source, j], (copy > cutoff).sum() - (test_w[i] > cutoff).sum())

    def test_micro_path_partitions_signed_moves(self):
        base = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=bool)
        cut = base ^ [True, False, True, False, True, False, True, False]
        test = base ^ [False, True, True, False, False, True, True, False]
        switched = np.array([[False, True, True, True, False, True, True, True]])
        alert = np.array([[{0: base, 1: cut, 4: test, 5: ~base}[s & 5] for s in range(16)]])
        result = dict(zip(PATH_FIELDS, micro_paths(alert, switched, switched)[0, 15], strict=True))
        for direction in ('rescue', 'loss'):
            for kind in ('cut_sufficient', 'test_sufficient', 'either_sufficient', 'joint_required'):
                self.assertEqual(result[f'{kind}_{direction}'], 1)
            self.assertEqual(result[f'rerouted_{direction}'], 3)
        self.assertEqual(result['delta'], 0)

    def test_single_image_zero_and_sign_changes_count_eligible_images(self):
        effects = np.array([[-1, -2, 0, 4], [+1, +3, 0, -5]])
        switch = np.array([[True, True, False, True], [True, True, False, True]])
        deltas = np.array([1, -1])
        got = single_stats(effects, switch, deltas, True)
        np.testing.assert_array_equal(got, [[3, 3, -1, 5, 2, 1, 1, 1, 1], [3, 3, -6, 2, 2, 1, 1, 0, 0]])
        off = single_stats(effects, switch, deltas, False)
        fields = dict(zip(SINGLE_FIELDS, off.T, strict=True))
        np.testing.assert_array_equal(fields['tested'], [0, 0])
        np.testing.assert_array_equal(fields['min_after'], deltas)
        np.testing.assert_array_equal(fields['max_after'], deltas)

    def test_csr_retains_signed_absolute_cohort_image_indices(self):
        a = np.array([[[0, -1, 0], [0, 0, 0]], [[2, 0, 1], [0, -4, 0]]])
        offsets, ids, effects = csr_effects(a, np.array([7, 12, 43]))
        np.testing.assert_array_equal(offsets, [0, 1, 1, 3, 4])
        np.testing.assert_array_equal(ids, [12, 7, 43, 12])
        np.testing.assert_array_equal(effects, [-1, 2, 1, -4])


if __name__ == '__main__':
    unittest.main()
