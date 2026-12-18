"""Small independent checks of routing, score ties, and the H comparison."""

import math
import unittest

import numpy as np

import cp_median as cm


class MedianControl(unittest.TestCase):
    def test_product_specific_equality_and_inactive_rows(self):
        features = np.array([.2, .3, .2, .3, .9])
        medians = np.array([.2, .2, .4, .4, .2])
        h = np.array([1, 1, 1, 1, 0], bool)
        both = cm.select(h, features, medians)
        np.testing.assert_array_equal(both, [[1, 1, 0, 0, 0], [0, 0, 1, 1, 0]])
        np.testing.assert_array_equal(both[0] ^ both[1], h)
        np.testing.assert_array_equal(cm.select(h, features, medians)[0],
                                      cm.select(h, features, medians + np.array([0, 0, 0, 0, .79]))[0])

    def test_quantile_ties_and_rankings(self):
        rng = np.random.default_rng(42)
        for test_size in (17, 120):
            cal = rng.integers(0, 13, (5, 22)).astype(np.float64) / 8
            test = rng.integers(0, 13, (5, test_size)).astype(np.float64) / 8
            eps = rng.integers(-2, 3, (5, test_size)) * 1.e-8
            test += eps
            cal[2] += 2.e-8
            y = np.resize([0, 1, 0, 2, 0], test_size).astype(np.int8)
            c_gate = rng.random(cal.shape[-1]) >= .5
            t_gate = rng.random(test.shape[-1]) >= .5
            lo, hi = np.array([[0, 3], [2, 1], [3, 2], [4, 4]], np.int32).T
            raw, merged = cm.encode_scores(test)
            ct, rv, cut = cm.read_product(cal, test, y, raw, merged, c_gate, t_gate, lo, hi)
            points = np.where(t_gate, test[hi], test[lo])
            oracle = cm.cd.scan.th
            expected_cut = np.sort(np.where(c_gate, cal[hi], cal[lo]), axis=1)[:, 20]
            np.testing.assert_array_equal(cut, expected_cut)
            raw_metrics = oracle.metrics(points, cut, y)
            merged_metrics = oracle.metrics(cm.p.merge(points), cm.p.merge(cut), y)
            np.testing.assert_array_equal(ct[:, :3], raw_metrics[:, :3])
            np.testing.assert_array_equal(ct[:, 5:], merged_metrics[:, :2])
            np.testing.assert_allclose(rv, np.column_stack((raw_metrics[:, 3:], merged_metrics[:, 3:])),
                                       rtol=0, atol=cm.TOL)
            fallback = cm.read_product(cal, test, y, None, merged, c_gate, t_gate, lo, hi)
            for a, b in zip((ct, rv, cut), fallback, strict=True):
                np.testing.assert_allclose(a, b, rtol=0, atol=cm.TOL)

    def test_integer_ap_recovers_equality_and_strict_win(self):
        label = np.array([0, 1, 2, 0], np.int8)
        y = label > 0
        bank = np.array([[1, 0, 1, 0], [0, 1, 1, 0], [1, -1, 0, 1]], np.float64)
        scale = math.lcm(*range(1, len(y) + 1))
        weights = [0] + [scale // i for i in range(1, len(y) + 1)]
        num = cm.ev.num(bank[0], y, weights)
        den = scale * int(y.sum())
        ref = np.full(24, num / den)
        scores = np.array([ref[0] + 2.e-16, 1., 5 / 12])
        flags, near, flips = cm.exact_ap(ref, scores, bank, label, np.ones(4, bool),
                                         np.arange(3), np.arange(3),
                                         (y, None, None, weights, [num] * 24, den), False)
        np.testing.assert_array_equal(flags, [0, cm.ev.FULL, 0])
        np.testing.assert_array_equal(near, [True, False, False])
        np.testing.assert_array_equal(flips, [24, 0, 0])

    def test_same_line_uses_independent_dataset_requirements(self):
        n = 4
        counts = {d: np.zeros((n, 7), np.int16) for d in cm.DS}
        ranks = {d: np.zeros((n, 6)) for d in cm.DS}
        old = {d + '_counts': q.copy() for d, q in counts.items()}
        old.update({d + '_rank': r.copy() for d, r in ranks.items()})
        for d in (cm.V, cm.M):
            counts[d][0, 0] = 1
            old[d + '_counts'][1, 0] = 1
        counts[cm.V][3, 0] = 2
        counts[cm.M][3, 1] = 2
        ranks[cm.K][0, 1] = .1
        ranks[cm.K][2, 1] = cm.TOL / 2
        old[cm.K + '_rank'][1, 1] = .1
        win, loss, same = cm.compare_h(counts, ranks, old)
        np.testing.assert_array_equal(win.all(1), [1, 0, 0, 0])
        np.testing.assert_array_equal(loss.all(1), [0, 1, 0, 0])
        np.testing.assert_array_equal(same.all(1), [0, 0, 1, 0])


if __name__ == '__main__':
    unittest.main()
