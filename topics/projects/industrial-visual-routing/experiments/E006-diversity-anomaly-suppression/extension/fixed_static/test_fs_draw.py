"""Synthetic P46 bitmap, product pooling and static-coordinate tests."""

from types import SimpleNamespace
import unittest

import numpy as np

import fs_data as data
import fs_draw as draw


class DrawTests(unittest.TestCase):
    def test_original_and_draw_axis(self):
        w = np.full((2, draw.REPS + 1), 4.0)
        w[1, 0] = 2.0
        control = np.full(draw.REPS + 1, 4.0)
        control[[0, 1, 8, 9, 2000]] = 3.0
        first, original = draw.joint_bits((w,), [(control,)], lambda a, b: a[0] > b[0])
        self.assertEqual(first[:, 0, [0, 1, 249]].tolist(), [[129, 128, 1], [129, 128, 1]])
        self.assertEqual(original[:, 0].tolist(), [True, False])
        self.assertEqual(draw.count(first[:, 0]).tolist(), [4, 4])

    def test_arbitrary_intersection_includes_same_draws_only(self):
        packed = np.zeros((2, len(draw.COLUMNS), draw.BYTES), np.uint8)
        packed[:, 0, 0] = 0b11100000
        packed[:, 5, 0] = 0b00111000
        packed[:, draw.ALL24, 0] = 0b11010000
        packed[:, draw.OWN, 0] = 0b01110000
        observed = np.ones((2, len(draw.COLUMNS)), bool)
        observed[0, 5] = False
        observed[1, draw.OWN] = False
        obj = draw.Draws({}, {}, packed, observed, draw.count(packed))
        horizontal = (draw.STATIC[0], draw.STATIC[5])
        result, counts, points = obj.intersection(horizontal, with24=False)
        self.assertEqual(result[:, 0].tolist(), [32, 32])
        self.assertEqual(counts.tolist(), [1, 1])
        self.assertEqual(points.tolist(), [False, True])
        result, counts, points = obj.intersection(horizontal)
        self.assertFalse(result.any())
        self.assertEqual(counts.tolist(), [0, 0])
        self.assertEqual(points.tolist(), [False, True])
        result, counts, points = obj.intersection(own_static=True, rows=[1, 0])
        self.assertEqual(result[:, 0].tolist(), [80, 80])
        self.assertEqual(counts.tolist(), [2, 2])
        self.assertEqual(points.tolist(), [False, True])
        _, counts, points = obj.intersection(with24=False)
        self.assertEqual(counts.tolist(), [draw.REPS, draw.REPS])
        self.assertTrue(points.all())
        with self.assertRaises(ValueError):
            obj.intersection('unknown')

    def test_product_draw_gather_and_aggregation(self):
        def encode(micro, fp, twice_roc):
            return micro + 256 * fp + 65536 * twice_roc

        first = np.array([[encode(1, 2, 7), encode(4, 0, 8)],
                          [encode(5, 2, 1), encode(6, 0, 2)]], dtype=np.uint32)
        last = np.array([[encode(2, 9, 5), encode(1, 5, 3)]], dtype=np.uint32)
        table = [first, last]
        values = data.draw_rows(table, [2, 0, 2, 1], 2)
        np.testing.assert_array_equal(values, np.vstack((last, first[0], last, first[1])))
        micro, fp, roc = data.pool([table, table], np.array([[2, 1], [0, 2]]),
                                   np.array([[10, 10], [20, 20]]), 2, ksdd=False)
        np.testing.assert_array_equal(micro, [[3, 5], [7, 7]])
        np.testing.assert_array_equal(fp, [[11, 5], [11, 5]])
        np.testing.assert_allclose(roc, [[.425, .35], [.175, .175]], rtol=0., atol=1.e-15)
        (ap,) = data.pool([[np.array([[.2, .7], [.5, .01]])]], np.array([[1]]),
                          np.array([[0, 0]]), 2, ksdd=True)
        np.testing.assert_array_equal(ap, [[.5, .01]])

    def test_constant_remapping_across_historical_lines(self):
        names = draw.STATIC
        triples = {2: (names[0], names[2], names[4]),
                   6: (names[1], names[3], names[4]),
                   7: (names[1], names[3], names[5])}
        source = SimpleNamespace(index=SimpleNamespace(TRIPLES=triples, LABELS=('W', *data.ROLES)),
                                 study='P43')
        lines = np.array([7, 2, 6, 2])
        own = data.own_columns(source, lines)
        np.testing.assert_array_equal(own, [[1, 3, 5], [0, 2, 4], [1, 3, 4], [0, 2, 4]])
        index = np.stack((np.column_stack((np.arange(4), own)), np.column_stack((np.arange(4), own + 6))))
        codes, origins = data.fixed_codes(source, index, lines)
        self.assertEqual(codes[names[5]].tolist(), [5, 11])
        self.assertEqual(origins[names[5]][0]['line'], 7)
        self.assertEqual(len(origins[names[4]]), 2)
        index[0, 3, 1] = 19
        with self.assertRaises(ValueError):
            data.fixed_codes(source, index, lines)


if __name__ == '__main__':
    unittest.main()
