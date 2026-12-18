import contextlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import center_stats as c


class FakeBatches:
    def __init__(self, data):
        self.data = np.asarray(data)
        self.reps = len(data) - 1

    def gather(self, metric, columns):
        matrix = np.column_stack((self.data * (metric + 1),
                                  np.full(self.reps + 1, np.nan)))
        return matrix[:, columns]


class StatsTest(unittest.TestCase):
    def test_paired_intervals_and_missing(self):
        # Distinct switches use different maximal errors. Include a W-only switch.
        l = np.zeros(5)
        w1 = np.array([4, 7, 4, 0, 5])
        w2 = np.array([2, -1, 10, 1, 2])
        b1 = np.array([1, 3, -2, 4, 1])
        r1 = np.array([2, 1, 2, 3, 2])
        a1 = np.array([4, 3, 0, 7, 4])
        w3 = np.array([0, 3, 1, -2, 12])
        data = np.column_stack((l, w1, b1, r1, a1, w2, -b1, -r1, -a1, w3))
        ix = np.array([[0, 1, 2, 3, 4, 0], [0, 5, 6, 7, 8, 0], [0, 9, -1, -1, -1, 0]])
        with contextlib.redirect_stdout(io.StringIO()):
            result, radius, counts = c.contrast_intervals(FakeBatches(data), ix, chunk=1)
            wide = c.contrast_intervals(FakeBatches(data), ix, chunk=3)
        for actual, expected in zip((result, radius, counts), wide, strict=True):
            np.testing.assert_array_equal(actual, expected)
        expected_1 = np.stack([b1, w1-r1, r1, w1-b1, w1, a1,
                               (b1+w1-r1)/2, (r1+w1-b1)/2, w1-r1-b1])
        expected_2 = np.stack([-b1, w2+r1, -r1, w2+b1, w2, -a1,
                               (-b1+w2+r1)/2, (-r1+w2+b1)/2, w2+r1+b1])
        expected = np.stack((expected_1, expected_2), axis=2)
        w = c.CONTRASTS.index('W-L')
        for j in range(len(c.CONTRASTS)):
            want = (np.column_stack((expected[j], w3)) if j == w else expected[j])
            size = want.shape[1]
            self.assertEqual(counts[0, j], size)
            np.testing.assert_allclose(result[0, j, :size, 0], want[0])
            np.testing.assert_allclose(result[0, j, :size, 1:3],
                                       np.quantile(want[1:], [.025, .975], axis=0).T)
            rad = np.quantile(abs(want[1:]-want[0]).max(1), .95)
            self.assertEqual(radius[0, j], rad)
            np.testing.assert_allclose(result[0, j, :size, 3:], want[0, :, None]+[-rad, rad])
            if size == 2:
                self.assertTrue(np.isnan(result[0, j, 2]).all())

    def test_switch_columns_and_product_omission(self):
        columns = ('L', 'AP192', 'one', 'two', 'B_one', 'R_one', 'A_one')
        fields = ('one', 'two')
        ix = c.switch_columns(columns, fields, {a: {'low': 'L'} for a in fields})
        np.testing.assert_array_equal(ix, [[0, 2, 4, 5, 6, 1], [0, 3, -1, -1, -1, 1]])
        raw = np.zeros((2, len(c.RAW), len(columns)))
        raw[:, c.RAW.index('micro_tp')] = [[1, 2, 3, 0, 2, 2, 2], [2, 2, 1, 4, 2, 2, 2]]
        raw[:, c.RAW.index('micro_tp_at_05')] = [[4, 4, 2, 2, 1, 1, 1], [0, 0, 3, 3, 2, 2, 2]]
        raw[:, c.RAW.index('auroc')] = .7
        raw[:, c.RAW.index('ap')] = [[.5], [.9]]
        raw[:, c.RAW.index('micro')] = [[4], [8]]
        raw[:, c.RAW.index('normal')] = 5
        point = np.array([[3, 4, 4, 4, 4, 4, 4], [0]*7, [0]*7, [.7]*7, [.7]*7,
                          np.array([4, 4, 5, 5, 3, 3, 3])/12])
        omitted, flags, full = c.omissions('MVTec', raw, point, ix, 1.e-14)
        np.testing.assert_array_equal(flags[:, 0, 0, 0], [0, 1])
        np.testing.assert_array_equal(flags[:, 0, 0, 1], [0, 1])
        np.testing.assert_array_equal(flags[:, 1, 0, :], [[1, 1], [0, 0]])
        np.testing.assert_array_equal(flags[:, 1, 1:4], -1)
        np.testing.assert_allclose(omitted[:, c.METRICS.index('ap')], [[.9]*7, [.5]*7])
        np.testing.assert_allclose(omitted[:, c.METRICS.index('micro_at_05')],
                                   raw[::-1, c.RAW.index('micro_tp_at_05')] / [[8], [4]])
        rows = list(c.omission_rows('MVTec', fields, flags, full))
        self.assertEqual(rows[0]['W_vs_L_omitted_wins'], 1)
        self.assertEqual(rows[0]['W_vs_AP192'], 0)
        self.assertIsNone(rows[1]['B_vs_L_omitted_wins'])
        alone = c.pool_products(raw[:1])
        no_omitted, no_flags, _ = c.omissions('KSDD2', raw[:1], alone, ix, 1.e-14)
        self.assertEqual(no_omitted.shape[0], 0)
        self.assertEqual(list(c.omission_rows('KSDD2', fields, no_flags, full))[0]
                         ['W_vs_L_omitted_wins'], None)

    def test_normal_paired_and_missing(self):
        v = np.array([[0., 5., np.nan], [1., 3., np.nan], [2., 1., np.nan]])
        z = c.normal_diagnostics(v, [0, 0], [1, 2])
        np.testing.assert_array_equal(z[0], [3, 3])
        np.testing.assert_array_equal(z[1], [3, 0])
        self.assertEqual(z[-3, 0], 2.)
        self.assertAlmostEqual(z[-2, 0], np.quantile(v[:, 1], .95)-np.quantile(v[:, 0], .95))
        self.assertAlmostEqual(z[-1, 0], np.std(v[:, 1]-v[:, 0]))
        self.assertTrue(np.isnan(z[-3:, 1]).all())

    def test_signed_batch_and_strict_publication(self):
        data = np.arange(len(c.METRICS)*3*4, dtype=float).reshape(len(c.METRICS), 3, 4)
        raw = np.arange(2*len(c.RAW)*4, dtype=float).reshape(2, len(c.RAW), 4)
        config = dict(arms=['a', 'b', 'c', 'd'], repetitions=2, block=3)
        with TemporaryDirectory() as prefix:
            folder = Path(prefix)
            hashes = {}
            for a, b in ((0, 3), (3, 4)):
                target = folder / 'batches' / f'{a:05}'
                target.mkdir(parents=True)
                arrays = {}
                for k, v in (('summary', raw[:, :, a:b]), ('draws', data[:, :, a:b])):
                    path = target / (k+'.npy')
                    arrays[k] = c.store(path, lambda fp: np.save(fp, v, allow_pickle=False), False)
                    self.assertEqual(arrays[k], c.store(
                        path, lambda fp: np.save(fp, v, allow_pickle=False), True))
                key = c.digest([c.digest(config), a, b, *config['arms'][a:b]])
                rec = target / 'accepted.json'
                rec.write_bytes(c.encode(dict(key=key, arrays=arrays, shape=list(data[:, :, a:b].shape))))
                hashes[str(a)] = c.hashfile(rec)
            rec = dict(categories=['a', 'b'], batches=hashes)
            signed = c.SignedBatches(folder, rec, config)
            np.testing.assert_array_equal(signed.points(), data[:, 0])
            np.testing.assert_array_equal(signed.products, raw)
            expected = np.column_stack((data[2][:, [3, 0]], np.full(3, np.nan), data[2][:, 3]))
            np.testing.assert_array_equal(signed.gather(2, [3, 0, -1, 3]), expected)
            bad = folder / 'batches/00000/draws.npy'
            with self.assertRaises((ValueError, AssertionError)):
                c.store(bad, lambda fp: np.save(fp, np.zeros(8)), False)
            bad.unlink()
            np.save(bad, np.zeros(1))
            with self.assertRaises((ValueError, AssertionError)):
                c.SignedBatches(folder, rec, config)


if __name__ == '__main__':
    unittest.main()
