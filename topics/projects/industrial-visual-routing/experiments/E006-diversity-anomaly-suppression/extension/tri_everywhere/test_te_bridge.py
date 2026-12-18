"""Exercise location joins and historical bootstrap bit ordering without full data."""

import unittest

import numpy as np

import te_bridge as b


class BridgeTest(unittest.TestCase):
    def test_coordinates_ignore_case_ordinal_and_preserve_orientation(self):
        a, z = b.KEYS[0], b.KEYS[-1]
        low, upper, other = b.t.TRIPLES[3]
        common = dict(row='3', trial='TR00004', case='TF99999', ordinal='42', state='5',
                      low=low, upper=upper, other=other)
        labels = [dict(common, cell=z, side=b.t.LABEL[1]), dict(common, cell=a, side=b.t.LABEL[0])]
        query = b.positions([labels[0], labels[1], labels[0]])
        self.assertEqual(query.tolist(), [[len(b.KEYS) - 1, b.t.COUNT + 3, 5], [0, 3, 5],
                                          [len(b.KEYS) - 1, b.t.COUNT + 3, 5]])
        loc = np.array([[0, 3, 5, 1, 0], [0, b.t.COUNT + 3, 5, 0, 0],
                        [len(b.KEYS) - 1, b.t.COUNT + 3, 5, 1, 1]], np.int32)
        self.assertEqual(b.locate(loc, query).tolist(), [2, 0, 2])
        self.assertEqual(b.locate(loc[[2, 0, 1]], query).tolist(), [0, 1, 0])
        with self.assertRaisesRegex(Exception, 'missing'):
            b.locate(loc[:2], query)
        with self.assertRaisesRegex(Exception, 'duplicate'):
            b.locate(loc[[0, 2, 2]], query)

    def test_p29_little_endian_bitmap_drops_original_draw(self):
        n = len(b.tri_stats.CHANNELS)
        mask = np.ones((2, n, b.draw.DRAWS), bool)
        # In row 1, draws 1, 8 and 2000 fail in one opponent and therefore in best24.
        failures = [1, 8, b.draw.DRAWS - 1]
        mask[1, 1, failures] = False
        mask[1, -1, failures] = False
        ready = np.ones((2, n), bool)
        packed = np.packbits(mask, axis=2, bitorder='little')
        result = b.unpack_midpoint(packed, ready, np.array([1, 0]))
        self.assertEqual(np.flatnonzero(result[0, -1] == 0).tolist(), [0, 7, 1999])
        self.assertEqual(np.packbits(result[0, -1])[[0, -1]].tolist(), [126, 254])
        self.assertTrue(result[1].all())
        mask[1, -1, 8] = True
        with self.assertRaisesRegex(Exception, 'intersection'):
            b.unpack_midpoint(np.packbits(mask, axis=2, bitorder='little'), ready, np.array([1]))

    def test_equal_counts_cannot_hide_a_shifted_win(self):
        counts = np.zeros((1, len(b.FREQUENCIES)), np.int16)
        against = np.zeros((1, len(b.REF)), np.int16)
        masks = np.array([[128]], np.uint8)
        readout = dict(counts=counts.copy(), against=against.copy(), mask=np.array([[64]], np.uint8))
        with self.assertRaisesRegex(Exception, 'each draw'):
            b.compare_readout(readout, np.array([0]), (counts, against, masks, []), 'synthetic')

    def test_native_count_and_rank_precision(self):
        a = np.array([[1., 2., 0.75]])
        expected = a.copy()
        expected[0, 2] += 1e-15
        self.assertLessEqual(b.readings(a, expected, 2, 'test', 1e-14), 1e-14)
        expected[0, 1] += 1e-15
        with self.assertRaisesRegex(Exception, 'counts'):
            b.readings(a, expected, 2, 'test', 1e-14)


if __name__ == '__main__':
    unittest.main()
