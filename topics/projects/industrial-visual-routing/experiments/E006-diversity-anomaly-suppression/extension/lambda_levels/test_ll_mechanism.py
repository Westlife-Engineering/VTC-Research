import csv
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import ll_mechanism as m


class TestMechanism(unittest.TestCase):
    def test_product_exchange_and_movements(self):
        # The two products are interleaved, with different lines and both directions of movement.
        ci = [np.array([0, 2, 4]), np.array([1, 3, 5])]
        qi = [np.array([0, 2, 4]), np.array([1, 3, 5])]
        products = np.array([0, 1, 0, 1, 0, 1])
        labels = np.array([0, 1, 1, 2, 2, 0], dtype=np.int8)
        cal = np.array([[[0.125, 0.5, 0.261, 0.75, -0.5, -0.625],
                         [0.125, 0.5, 0.251, 1.0, -0.5, -0.625]]])
        test = np.array([[[0.256, 0.875, 0.3125, 0.6, 0.0, 0.8],
                          [0.254, 0.5, 0.3, 1.025, 0.260, 0.75]]])
        expected_cuts = np.array([[[0.261, 0.75], [0.251, 1.0]]])
        own = test > expected_cuts[..., products]
        raw_counts = np.array([[[[1, 0, 1], [1, 1, 1]], [[1, 1, 2], [0, 0, 1]]]])
        quality = np.zeros((1, 2, 13))
        quality[..., :3] = raw_counts.sum(axis=2)
        for score, cut, offset, inclusive in (
                (test, expected_cuts, 0, False),
                (np.round(8 * test) / 8, np.round(8 * expected_cuts) / 8, 3, True),
                (np.round(8 * test) / 8, np.round(8 * expected_cuts) / 8, 5, False)):
            alarm = (score >= cut[..., products]) if inclusive else (score > cut[..., products])
            for j, label in enumerate((1, 0)):
                quality[..., offset + j] = alarm[..., labels == label].sum(-1)
        self.assertTrue(np.any(own != (np.round(8 * test) / 8 > np.round(8 * expected_cuts[..., products]) / 8)))

        result, packed, cuts = m.score_exchanges(cal, test, ci, qi, products, labels,
                                                  expected_cuts, raw_counts, quality)
        np.testing.assert_array_equal(cuts[:, :, 0], expected_cuts)
        np.testing.assert_array_equal(cuts[:, :, 1], np.round(8 * expected_cuts) / 8)
        unpacked = np.unpackbits(packed, axis=-1, count=len(labels), bitorder='little')
        for rule in range(2):
            get = (lambda x: round(8 * x) / 8) if rule else float
            for scenario, ca, te in ((0, 1, 1), (1, 0, 1), (2, 1, 0), (3, 0, 0)):
                expected = np.array([get(test[0, te, i]) > get(expected_cuts[0, ca, products[i]])
                                     for i in range(len(labels))])
                np.testing.assert_array_equal(unpacked[0, 0, rule, scenario], expected)
                for p, pos in enumerate(qi):
                    for y in range(3):
                        observed = result[0, 0, rule, scenario, p, y]
                        prior = unpacked[0, 0, rule, 0].astype(bool)
                        base = prior[(products == p) & (labels == y)]
                        now = expected[(products == p) & (labels == y)]
                        direct = ((base & now).sum(), (~base & ~now).sum(),
                                  (~base & now).sum(), (base & ~now).sum())
                        np.testing.assert_array_equal(observed, direct)
        rows = m.encode_alarms(result[0, 0, 0, :, 0])
        self.assertEqual(len(rows), len(m.ALARMS))
        self.assertEqual(dict(zip(m.ALARMS, rows, strict=True))['normal_cal_and_test_exited'], 1)
        np.testing.assert_array_equal(result[0, 0, 0, 1, 0, 0, 2:], [0, 1])

    def test_rank_exchange_only_depends_on_test(self):
        quality = np.zeros((1, 2, 13))
        quality[0, :, [7, 8]] = [[0.9, 0.8], [0.7, 0.6]]
        quality[0, :, [10, 11]] = [[0.5, 0.4], [0.3, 0.2]]
        result = m.rank_exchanges(quality)
        self.assertEqual(result.shape, (1, 1, 2, 4, 2))
        np.testing.assert_array_equal(result[0, 0, 0], [[0.8, 0.6], [0.8, 0.6], [0.9, 0.7], [0.9, 0.7]])
        np.testing.assert_array_equal(result[0, 0, 1], [[0.4, 0.2], [0.4, 0.2], [0.5, 0.3], [0.5, 0.3]])

    def test_csv_verification_uses_original_bytes(self):
        with TemporaryDirectory(dir='/tmp', prefix='e006-ll-mechanism-') as temp:
            path = Path(temp) / 'fold' / 'report.csv'
            args = (path, ('product', 'n'), [('p', 1)])
            proof = m.csv_file(*args, verify=False)
            self.assertEqual(m.csv_file(*args, verify=True), proof)
            with self.assertRaises(ValueError):
                m.csv_file(path, ('product', 'n'), [('p', 2)], verify=True)
            with path.open() as stream:
                self.assertEqual(list(csv.reader(stream)), [['product', 'n'], ['p', '1']])


if __name__ == '__main__':
    m.ll.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'source the E006 CPU runtime')
    unittest.main()
