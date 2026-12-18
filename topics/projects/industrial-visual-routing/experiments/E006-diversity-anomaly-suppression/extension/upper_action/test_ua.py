"""Small CPU regression tests for the P45 direction, gates and archive binding."""
import pickle
import unittest

import numpy as np

import ua_grid as u
import ua_probe as probe
import ua_run as scan


class UpperActionTest(unittest.TestCase):
    def test_registered_coordinates_and_isolation(self):
        self.assertEqual(u.TOTAL, 314880000)
        self.assertEqual(scan.tasks(), [(k, 0, 15) for k in u.RISK])
        self.assertEqual(u.HISTORY_LINES, ((2, 24), (3, 25), (6, 102), (7, 103)))
        self.assertEqual([u.labels()[current]['prior'] for _, current in u.HISTORY_LINES],
                         ['RGD341', 'RGD343', 'RGD093', 'RGD095'])
        self.assertEqual(u.UPPER[5:7], ('ST', 'B1'))
        self.assertEqual(u.UPPER[30:33], ('V', 'X_OO_0p25_ZO', 'X_OO_0p5_ZO'))
        self.assertEqual(len(u.h.LINES), 8)
        self.assertEqual(len(u.weighted.RISK), 3465)
        self.assertIs(u.h.Library.__init__.__globals__['Product'], u.h.Product)
        self.assertIs(u.Library.__init__.__globals__['Product'], u.Product)
        self.assertIs(pickle.loads(pickle.dumps(scan.tile_task)), scan.tile_task)

    def test_closed_gates_recalibrate_original_scores(self):
        rng = np.random.default_rng(45)
        n, m = 43, 30
        cal, test = (rng.integers(-24, 24, (size, len(u.ENDPOINTS))) / 8.
                     for size in (n, m))
        risks = tuple(rng.integers(0, 7, size).astype(np.float64) for size in (n, m))
        cp = tuple(rng.integers(-1, 4, size).astype(np.float64) for size in (n, m))
        y = np.resize(np.asarray([0, 1, 2], np.int8), m)
        item = dict(indices=(np.arange(n), np.arange(m)), y=y, scores=(cal, test), c=cp)
        axis = np.r_[np.unique(np.concatenate(risks)), np.inf]
        part = u.Product(u.V, item, dict(zip((('cal', u.V), ('test', u.V)), risks)), axis)
        dc = np.zeros((len(u.LINES), len(axis), 7), np.int16)
        dr = np.zeros((len(u.LINES), len(axis), 6), np.longdouble)
        count_idx = ((0, 1), (3, 4), (5, 6))
        for level, changed in ((0., True), (0., False), (-np.inf, True), (np.inf, True), (2., True)):
            self.assertEqual(part.update(level, dc, dr), changed)
            np.testing.assert_array_equal(np.cumsum(dc, axis=1), part.cnt)
            np.testing.assert_allclose(np.cumsum(dr, axis=1), part.rank, atol=1e-14, rtol=0)
            for line, triple in enumerate(u.TRIPLES):
                lo, upper, other = (u.ENDPOINTS.index(x) for x in triple)
                for j, cut in enumerate(axis):
                    a, b = [scores[np.arange(len(x)), np.where(x < cut, lo, np.where(c >= level, upper, other))]
                            for scores, x, c in zip((cal, test), risks, cp, strict=True)]
                    threshold = np.sort(a)[(95 * n + 99) // 100 - 1]
                    alarms = (b > threshold, b > threshold - 1.e-6, b > threshold + 1.e-6)
                    for picked, (i, k) in zip(alarms, count_idx, strict=True):
                        self.assertEqual(part.cnt[line, j, i], np.count_nonzero(picked & (y == 1)))
                        self.assertEqual(part.cnt[line, j, k], np.count_nonzero(picked & (y == 0)))
                    self.assertEqual(part.cnt[line, j, 2], np.count_nonzero(alarms[0] & (y > 0)))

    def test_historical_lane_projection(self):
        u_dtype, line_dtype, state_dtype = np.uint16, np.uint8, np.uint16

        def make_row(first, level, height, line):
            w = 4
            offset = ((level - first) * height + line) * w
            counts = np.zeros((level - first + 1, height, len(u.FIELDS)), np.uint16)
            counts[level - first, line, :] = 2
            return dict(
                u=np.asarray([level - 1, level, level, level, level + 1], u_dtype),
                line=np.asarray([0, line - 1, line, line, 0], line_dtype),
                state=np.asarray([1, 0, 1, 3, 0], state_dtype),
                counts=counts,
                change=np.asarray([offset - w, offset, offset + 1, offset + w], np.uint32),
                conditions=np.asarray([0, 0, 896, 0], np.uint16),
                decisions=np.asarray([1, 7, 15, 1], np.uint64),
                drop_fp=np.asarray([False, False, True, True, False]),
                drop_both=np.asarray([False, False, True, True, False]),
                **{k: np.arange(5 * (7 if k.endswith('_counts') else 6 if k.endswith('_rank') else 3),
                                dtype=np.int16 if k.endswith('_counts') else np.float64).reshape(5, -1)
                   for k in probe.POINT if '_' in k and not k.startswith('drop_')},
            )

        historical, current = u.HISTORY_LINES[0]
        a = probe.lane(make_row(5, 5, len(u.LINES), current), 5, current, 4, len(u.LINES), 5)
        b = probe.lane(make_row(6, 9, len(u.h.LINES), historical), 9, historical, 4, len(u.h.LINES), 6)
        np.testing.assert_array_equal(a['state'], [1, 3])
        np.testing.assert_array_equal(a['change'], [0, 1])
        probe.compare(a, b, 'synthetic', exact=True)
        for key in ('counts', 'state', 'conditions', 'decisions', 'VisA_rank', 'MVTec_minimum'):
            with self.subTest(key=key):
                changed = dict(a)
                changed[key] = changed[key].copy()
                changed[key].flat[-1] += 1
                with self.assertRaisesRegex(ValueError, 'synthetic ' + key):
                    probe.compare(changed, b, 'synthetic', exact=True)


if __name__ == '__main__':
    unittest.main()
