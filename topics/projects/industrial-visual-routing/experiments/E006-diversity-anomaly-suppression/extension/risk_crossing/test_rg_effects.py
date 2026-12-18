"""Bounded checks for the P31 fixed-position factorial replay."""

import unittest

import numpy as np

import rg_effects as fx


class FixedPositionChecks(unittest.TestCase):
    def test_union_keeps_single_winners_and_pairs_by_quartet(self):
        quartet = np.array([[0, 1, 2, 3], [8, 9, 10, 11]])
        line = np.array([0, 0, 1, 3, 4, 10, 11])
        state = np.array([1, 4, 1, 6, 5, 1, 1])
        group, pos, native = fx.union(line, state, 7, quartet)
        np.testing.assert_array_equal(group, [0, 0, 0, 1])
        np.testing.assert_array_equal(pos, [1, 4, 6, 1])
        np.testing.assert_array_equal(native, [[0, 2, -1, -1], [1, -1, -1, -1],
                                               [-1, -1, -1, 3], [-1, -1, 5, 6]])
        _, _, none = fx.union(np.array([4, 5]), np.array([1, 2]), 7, quartet)
        self.assertEqual(none.shape, (0, 4))

    def test_duplicate_native_coordinate_fails(self):
        with self.assertRaises(Exception):
            fx.union(np.array([1, 1]), np.array([2, 2]), 4, np.array([[0, 1, 2, 3]]))

    def test_factorial_and_ranking_invariance(self):
        values = np.array([[10, .8], [7, .8], [12, .9], [13, .9]])
        effects = fx.substitution(values)
        np.testing.assert_allclose(effects, [[-3, 0], [2, .1], [3, .1], [4, 0], [-1, 0], [4, .1]],
                                   atol=1e-15, rtol=0)

    def test_concentration_orientation(self):
        scores = np.arange(18., dtype=np.float64).reshape(3, 6)
        cp = np.array([True, False, True])
        for side in (False, True):
            values, mask = fx.routed(scores, cp, np.arange(6), side)
            for i in range(len(scores)):
                np.testing.assert_array_equal(
                    values[i], np.r_[scores[i, 0], scores[i, 2:] if cp[i] == side
                                    else np.repeat(scores[i, 1], 4)])
            np.testing.assert_array_equal(mask, cp == side)

    def test_hybrid_counts_match_direct_scoring_including_ties(self):
        cal = np.array([[0, 0, 1, 2, 1], [1, 1, 2, 3, 0], [2, 1, 3, 4, 1],
                        [0, 0, 1, 2, 0]], dtype=np.float64)
        test = np.array([[2, 1, 3, 3, 1], [3, 2, 4, 3, 3], [1, 0, 1, 4, 1],
                         [1, 1, 2, 3, 0], [4, 4, 2, 1, 4]], dtype=np.float64)
        zc, zt = np.array([0., 1., 1., 2.]), np.array([0., 1., 1., 2., 2.])
        z = np.array([-np.inf, 0., 1., 1.5, 2., np.inf])
        y = np.array([0, 1, 0, 1, 2], dtype=np.int8)
        raw, _ = fx.rank_and_alarms(cal, test, zc, zt, y, z)
        observed = fx.mixed(raw, test, zt, y, z)
        for i, threshold in enumerate(z):
            for w in range(3):
                for c, (ca, ta) in enumerate(((0, 0), (w + 1, 0), (0, w + 1), (w + 1, w + 1))):
                    cut = np.where(zc >= threshold, cal[:, ca + 1], cal[:, 0]).max()
                    score = np.where(zt >= threshold, test[:, ta + 1], test[:, 0])
                    alarms = score > cut
                    np.testing.assert_array_equal(observed[i, w, c],
                                                  [int(alarms[y == k].sum()) for k in (1, 0)])
        np.testing.assert_array_equal(observed[-1], np.broadcast_to(observed[-1, 0, 0], (3, 4, 2)))


if __name__ == '__main__':
    unittest.main()
