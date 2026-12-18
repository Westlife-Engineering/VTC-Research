"""Small CPU checks for the P51 intervention arithmetic."""
import unittest

import numpy as np

from ct_metrics import (GroupFrequency, alarm_events, ap_exchange, bottleneck, distinct,
                        joint_partition, tie_rank)


class CoverageTransfer(unittest.TestCase):
    def test_strict_alarm_hybrids_and_group_frequency(self):
        # FR cut .50, FO cut .75. An exact tie never alarms.
        scores = np.array([[[0., .5, .51, .75, .25, .95],
                            [0., .75, .76, .50, .75, .96]]], dtype=np.float64)
        labels = np.array([1, 1, 0, 2])
        cut, observation, events, cal, test = alarm_events(scores, 2, labels)
        np.testing.assert_array_equal(cut, [[.5, .75]])
        np.testing.assert_array_equal(observation, [[[2, 0, 3], [1, 0, 2]]])
        np.testing.assert_array_equal(events[0, :, 0], [[0, 2], [0, 1], [0, 1]])
        np.testing.assert_array_equal(events[0, :, 1], [[0, 0], [1, 0], [0, 0]])
        np.testing.assert_array_equal(cal, [[False, True]])
        freq = GroupFrequency(['g1', 'g1', 'g2', 'g3'])
        freq.add(0, test[0], np.array([7]))
        np.testing.assert_array_equal(freq.values[:, 0], [[7, 7, 7], [1, 1, 1]])
        belongs = labels == 1
        eligible = GroupFrequency(['g1', 'g2', 'g2', 'g3'], belongs)
        eligible.add(0, test[0] & belongs, np.array([7]))
        np.testing.assert_array_equal(eligible.eligible, [True, True, False])
        np.testing.assert_array_equal(eligible.values[:, 0], [[7, 7, 0], [1, 1, 0]])

    def test_rank_ties_and_class_exchange(self):
        y = np.array([0, 0, 1, 2])
        test = np.array([[[.61, .25, .63, .10], [.64, .25, .60, .67]],
                         [[.25, .25, .25, .25], [.25, .25, .25, .25]]])
        ap = ap_exchange(test, y)
        np.testing.assert_allclose(ap[0, 0], [.75, .5, 5 / 6, 5 / 6], rtol=0, atol=1e-14)
        np.testing.assert_allclose(ap[0, 1], [0.5 * (0.5 + 0.5), .5, 2 / 3, 2 / 3],
                                   rtol=0, atol=1e-14)
        np.testing.assert_array_equal(ap[1], .5)
        np.testing.assert_array_equal(tie_rank(np.array([[.2, .2, .3, .2]]), y, ap=False), [.75])

    def test_many_ties_agree_with_original_scorer(self):
        from stats_bootstrap6 import ArmOrder

        rng = np.random.default_rng(1475)
        y = np.array([0, 0, 1, 2, 0, 1, 0, 0, 1])
        scores = rng.integers(0, 7, size=(64, len(y))).astype(np.float64) / 8
        n_negative = np.array([(y == 0).sum()])
        n_positive = len(y) - n_negative
        auc, ap = [], []
        for row in scores:
            order = ArmOrder.from_scores(np.array([0.5]), row, y)
            _, _, roc, precision = order.estimates(np.ones((1, 1), dtype=np.int32),
                                                    np.ones((1, len(y)), dtype=np.int32),
                                                    n_negative, n_positive)
            auc.extend(roc)
            ap.extend(precision)
        np.testing.assert_array_equal(tie_rank(scores, y, ap=False), auc)
        np.testing.assert_allclose(tie_rank(scores, y, ap=True), ap, rtol=0, atol=1e-14)

    def test_receipt_detects_changed_artifact(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from common6 import R
        from ct_run import Evidence

        with TemporaryDirectory(prefix='p51-test-receipt-', dir=R / 'tmp') as scratch:
            root = Path(scratch)
            array = np.arange(12).reshape(3, 4)
            written = Evidence(root / 'run', root)
            written.array('test', array)
            replay = Evidence(root / 'run', root, verify=True)
            replay.array('test', array)
            self.assertEqual(written.files, replay.files)
            loaded = np.load(root / 'run' / 'test.npy', mmap_mode='r', allow_pickle=False)
            self.assertFalse(loaded.flags.writeable)
            np.testing.assert_array_equal(loaded, array)
            with self.assertRaises(ValueError):
                Evidence(root / 'run', root, verify=True).array('test', array + 1)

    def test_position_multiplicity_and_bitmap_partitions(self):
        pairs = distinct(np.array([[8, 1], [5, 5], [8, 1], [1, 8]]))
        np.testing.assert_array_equal(pairs.weights, [1, 1, 2])
        np.testing.assert_array_equal(pairs.inverse, [2, 1, 2, 0])
        draw = np.zeros((1, 2, 2000), dtype=np.uint8)
        draw[0, 0, [0, 7, 9]] = 1
        draw[0, 1, [7, 8, 1999]] = 1
        packed = np.packbits(draw, axis=2)
        np.testing.assert_array_equal(joint_partition(packed, np.array([[3, 3]])), [[1, 2, 2, 1995]])
        with self.assertRaises(ValueError):
            joint_partition(packed, np.array([[3, 4]]))
        np.testing.assert_array_equal(bottleneck(np.array([[[1, 2, 1], [3, 2, 1]]])), [[5, 4]])


if __name__ == '__main__':
    unittest.main()
