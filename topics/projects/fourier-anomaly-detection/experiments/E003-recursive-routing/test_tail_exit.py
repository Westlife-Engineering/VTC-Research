"""D112. Expand tiny resamples, sort literal visible tuples and enumerate all pairs."""
import unittest

import numpy as np

import tail_exit as te


def visible(x, y, level):
    return int(level), float(y if level == 1 else x)


def literal_auc(x, y, stage, positive, weights):
    groups = [[], []]
    for i, count in enumerate(weights):
        groups[int(positive[i])].extend([visible(x[i], y[i], stage[i])] * int(count))
    neg, pos = groups
    if not neg or not pos:
        return np.nan
    return sum((p > n) + .5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


class TestTailExit(unittest.TestCase):
    def test_weighted_threshold_and_visible_calibration(self):
        rng = np.random.default_rng(42)
        for n in (1, 2, 19, 20, 21, 39, 40, 41):
            w = rng.integers(0, 4, (7, n), dtype=np.int32)
            w[0] = 1
            w[1:, 0] = 2
            y = rng.integers(-5, 6, n).astype(float)
            for x in (y, -y, np.zeros(n), rng.normal(size=n), rng.integers(-2, 3, n)):
                t, l, h = te.bounds(x, y, w)
                for a in (t, l, h):
                    self.assertEqual(a.shape, (len(w),))
                views = [te.apply(x, y, t, l, h, mode) for mode in te.MODES]
                for j, row in enumerate(w):
                    ids = np.repeat(np.arange(n), row)
                    k = len(ids) - len(ids) // 20 - 1
                    expected = sorted(y[ids])[k]
                    self.assertEqual(t[j], expected)
                    self.assertEqual(l[j], min(x[i] for i in ids if y[i] >= expected))
                    self.assertEqual(h[j], max(x[i] for i in ids if y[i] <= expected))
                    for alarm, stage in views:
                        self.assertEqual(alarm.dtype, np.bool_)
                        self.assertEqual(stage.dtype, np.int8)
                        self.assertEqual(stage.shape, w.shape)
                        keys = sorted(visible(x[i], y[i], stage[j, i]) for i in ids)
                        self.assertEqual(keys[k], (1, expected))
                        np.testing.assert_array_equal(alarm[j, ids], y[ids] > expected)
                        self.assertTrue((stage[j, ids[y[ids] == expected]] == 1).all())

    def test_zero_weight_omitted_and_extreme_counts(self):
        x = np.array([-3., 1., 2., 3., 8.])
        y = np.array([0., 2., 1., 1., 3.])
        w = np.array([[15, 0, 2, 2, 1], [0, 1, 0, 0, 0]], dtype=np.int64)
        t, l, h = te.bounds(x, y, w)
        np.testing.assert_array_equal(t, [1, 2])
        np.testing.assert_array_equal(l, [2, 1])
        np.testing.assert_array_equal(h, [3, 1])
        # The omitted high-y observation can be falsely cleared out of sample.
        alarm, stage = te.apply(x, y, t, l, h, "both")
        self.assertFalse(alarm[0, 1])
        np.testing.assert_array_equal(stage[0], [0, 0, 1, 1, 2])
        np.testing.assert_array_equal(te.bounds(x, y, w * 2**32), (t, l, h))

    def test_strict_boundaries_and_lazy_replay(self):
        t, l, h = 4., -1., 2.
        x = np.array([np.nextafter(l, -np.inf), l, 0., h, np.nextafter(h, np.inf)])
        y = np.array([9., t, np.nextafter(t, np.inf), np.nextafter(t, -np.inf), -7.])
        expected = {"both": [0, 1, 1, 1, 2], "low": [0, 1, 1, 1, 1], "high": [1, 1, 1, 1, 2]}
        for mode, levels in expected.items():
            masked = np.where(np.array(levels) == 1, y, np.nan)
            alarm, stage = te.apply(x, masked, t, l, h, mode)
            np.testing.assert_array_equal(stage, [levels])
            for i, level in enumerate(levels):
                calls = []

                def secondary():
                    self.assertEqual(level, 1, "read late score for a stopped request")
                    calls.append(i)
                    return y[i]

                yes, actual, key = te.decide(x[i], t, l, h, mode, secondary)
                self.assertIs(type(yes), bool)
                self.assertIs(type(actual), int)
                self.assertEqual(calls, [i] if level == 1 else [])
                self.assertEqual(actual, level)
                self.assertEqual(key, visible(x[i], y[i], level))
                self.assertEqual(yes, key > (1, t))
                self.assertEqual(yes, alarm[0, i])
        self.assertEqual(te.decide(0., 3., 0., 0., "both", lambda: 3.), (False, 1, (1, 3.)))

    def test_weighted_auc_literal(self):
        rng = np.random.default_rng(103)
        for n in (2, 13, 26):
            draws = 19
            x, y = rng.integers(-2, 4, (2, n))
            positive = np.arange(n) % 2 == 0
            stage = rng.integers(0, 3, (draws, n), dtype=np.int8)
            stage[:3] = np.arange(3)[:, None]
            w = rng.integers(0, 4, stage.shape, dtype=np.int32)
            w[:, :2] = 1
            w[-2:] = np.stack([positive, ~positive])
            for weights in (None, w):
                rows = np.ones_like(stage) if weights is None else w
                expected = [literal_auc(x, y, s, positive, r) for s, r in zip(stage, rows)]
                actual = te.auc(x, y, stage, positive, weights=weights)
                np.testing.assert_array_equal(actual, expected)
            self.assertTrue(np.isnan(te.auc(x, y, stage, np.ones(n, bool))).all())
            self.assertTrue(np.isnan(te.auc(x, y, stage, np.zeros(n, bool))).all())

    def test_auc_observable_only(self):
        x = np.array([-8., -8., 1., 2., 5., 6.])
        y = np.array([np.nan, np.nan, 3., 3., np.nan, np.nan])
        stage = np.array([[0, 0, 1, 1, 2, 2], [0, 0, 0, 2, 2, 2]], np.int8)
        labels = np.tile([True, False], 3)
        visible_only = te.auc(x, y, stage, labels)
        np.testing.assert_array_equal(visible_only, [4 / 9, 3.5 / 9])
        y[[0, 1, 4, 5]] = [900., -900., 0., 1.]
        np.testing.assert_array_equal(te.auc(x, y, stage, labels), visible_only)

    def test_invalid(self):
        bad = self.assertRaises
        for w in ([[0, 0]], [[0, -1]], [[1., 2.]], [[True, False]], [[1]], [1, 1],
                  np.array([[2**63, 1]], np.uint64)):
            with bad(ValueError):
                te.bounds([0, 1], [0, 1], w)
        with bad(ValueError):
            te.bounds([1., np.inf], [1., 2.], [[1, 2]])
        with bad(ValueError):
            te.apply([1.], [np.nan], 0., 1., 2., "both")
        with bad(ValueError):
            te.apply([1.], [0.], 0., 2., 1., "both")
        with bad(ValueError):
            te.decide(1., 0., 0., 2., "both", lambda: np.nan)
        with bad(ValueError):
            te.decide(1., 0., 0., 2., "other", lambda: 0.)
        with bad(ValueError):
            te.auc([1.], [0.], [[3]], [False])
        with bad(ValueError):
            te.auc([1.], [0.], [[1]], [1])
        with bad(ValueError):
            te.auc([1.], [0.], [[1]], [True], weights=[[1], [1]])


if __name__ == "__main__":
    unittest.main()
