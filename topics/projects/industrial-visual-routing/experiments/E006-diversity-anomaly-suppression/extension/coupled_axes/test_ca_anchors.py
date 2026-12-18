"""Synthetic checks for P24b anchors. No frozen input or report is read."""
import unittest
from unittest.mock import patch

import numpy as np

import ca_anchors as ca


class AnchorTests(unittest.TestCase):
    def test_anchor_preserves_gate_and_endpoint_order_and_signed_directions(self):
        signal, threshold, low = ca.ANCHORS[0][1:]
        rows = [dict(signal=signal, t=threshold, low=low, high='second'),
                dict(signal=signal, t=threshold, low='first', high=low)]
        actual = ca._anchor_rows(['first', 'second'], rows)
        self.assertEqual(len(actual), 6)
        self.assertEqual([row['high'] for row in actual], ['first', 'second'] * 3)
        self.assertEqual([(i, d, old) for i, d, old in ca._overlaps(actual)], [(0, 1, 1), (1, 0, 0)])
        self.assertEqual([row['index'] for row in actual], list(range(6)))

    def test_observed_uses_original_cut_and_fixed_calibration_after_swap(self):
        fields = dict(center=np.array([[0., .5, 0.], [0., .7, 0.]]),
                      labels=np.array([0, 1, 0, 2]),
                      cal_scores=np.array([[0., .12, .25, .49], [0., .20, .45, 1.],
                                           [0., .13, .25, .5]]),
                      test_scores=np.array([[.49, .61, .50, .82], [.8, .91, 1., .89],
                                            [.51, .62, .25, .82]]))
        ca_gate = np.array([False, False, True, True])
        ta_gate = np.array([False, True, True, False])
        result = ca._orientation(fields, [0, 1, 2], ca_gate, ta_gate)
        np.testing.assert_array_equal(result['cut'][0, [0, 2, 4, 5, 10, 11]], [.49, 1., .99, .5, .49, 1.])
        self.assertEqual(result['observed'][0, 2, 0], 0)
        self.assertEqual(result['observed'][0, 10, 0], 1)
        np.testing.assert_array_equal(result['observed'][0, 2, 3:], result['observed'][0, 10, 3:])
        self.assertEqual(result['observed'][1, 2, 1], 0)
        self.assertEqual(result['inclusive'][2, 1], 1)
        np.testing.assert_array_equal(result['counts'], [[2, 1, 0, 1], [2, 1, 1, 0]])

    def test_paired_deletions_follow_image_order_and_keep_both_precisions(self):
        labels = np.array([0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 0, 1])
        gate = np.arange(len(labels)) % 2 == 0
        low = np.where(gate, 2 - labels, 1 + labels).astype(float)
        high = np.where(gate, 1 + labels, 2 - labels).astype(float)
        high[0] += .25
        high[2] = high[0] + .03
        result = ca._preference(labels, low, high, gate)
        reverse = ca._preference(labels, high, low, gate)
        np.testing.assert_array_equal(result['preference'], -reverse['preference'])
        np.testing.assert_array_equal(result['omit'], -reverse['omit'])
        self.assertGreater(result['preference'][0, 1, 1], result['preference'][1, 1, 1])
        self.assertTrue(result['stage'].all())
        for mode, score in enumerate((np.stack([low, high]), ca.sm.merge(np.stack([low, high])))):
            for image in range(len(labels)):
                side = int(gate[image])
                use = (gate == side) & (np.arange(len(labels)) != image)
                absolute = ca.metrics(score[:, use], np.zeros(2), labels[use])[:, [4, 3]]
                expected = absolute[side] - absolute[1 - side]
                np.testing.assert_allclose(result['omit'][mode, image], expected, rtol=0, atol=1e-14)
            for side in (0, 1):
                images = np.flatnonzero(gate == side)
                delta = result['omit'][mode, images]
                np.testing.assert_array_equal(result['omit_mean'][mode, side], delta.mean(0))
                np.testing.assert_array_equal(result['omit_extrema'][mode, side],
                                              np.stack([delta.min(0), delta.max(0)], -1))
                np.testing.assert_array_equal(result['omit_extrema_index'][mode, side],
                                              images[np.stack([delta.argmin(0), delta.argmax(0)], -1)])

    def test_missing_class_after_removal_fails_complete_image_check(self):
        labels = np.array([0, 0, 1, 1, 0, 0, 1, 1])
        gate = np.array([True, False, True, False, False, False, False, False])
        low = np.where(gate, 1 - labels, labels).astype(float)
        high = np.where(gate, labels, 1 - labels).astype(float)
        result = ca._preference(labels, low, high, gate)
        np.testing.assert_array_equal(result['stage'], [True, False, False])
        self.assertTrue(np.isnan(result['omit'][:, gate]).all())
        self.assertTrue((result['omit_extrema_index'][:, 1] == -1).all())

    def test_readout_rule_order_and_each_control_are_preserved(self):
        obs = np.zeros((2, 1, 2, 2, 2, 6))
        ctl = np.zeros((2, 2, 3, 6))
        obs[:, :, :, 0, :, 0] = 4
        obs[:, :, :, 1, :, 0] = 2
        ctl[:, :, :, 0] = [1, 2, 3]
        obs[:, :, :, 0, :, 3] = .8
        ctl[:, 1, 0, 3] = .8
        inclusive = np.zeros((2, 1, 2, 2, 3))
        inclusive[..., 0] = 5
        ctl_inclusive = np.zeros((2, 3, 3))
        ctl_inclusive[..., 0] = 1
        k = np.ones((1, 2, 2, 2, 3), dtype=bool)
        k[:, :, 1, :, 2] = False
        wins = ca._joint_readouts(obs, ctl, inclusive, ctl_inclusive, k)
        self.assertEqual(wins.shape, (1, 2, 12, 2, 3))
        np.testing.assert_array_equal(wins[0, 0, :, 0],
                                      [[1, 1, 1], [1, 1, 0], [0, 1, 1], [0, 1, 0],
                                       [1, 0, 0], [1, 0, 0], [0, 0, 0], [0, 0, 0],
                                       [1, 1, 1], [1, 1, 0], [0, 1, 1], [0, 1, 0]])

    def test_dataset_pooling_and_exact_ksdd2_ties(self):
        names = (*ca.se.REF, 'one', 'two')
        width = len(names)
        fields = dict(center=np.zeros((2, width)), labels=np.array([0, 1, 0, 1]),
                      cal_scores=np.broadcast_to([0., .25, .25, .5], (width, 4)),
                      test_scores=np.broadcast_to([0., 1., .25, .5], (width, 4)),
                      cal_risk=np.broadcast_to([0., 1., 2., 3.], (len(ca.se.SIGNALS), 4)),
                      test_risk=np.broadcast_to([0., 1., 2., 3.], (len(ca.se.SIGNALS), 4)))
        anchors = [dict(low='one', high='two', signal='mean4', t=2.)]
        product = ca._product_metrics(fields, names, anchors)
        stacked = {key: np.repeat(value[None], 28, axis=0) for key, value in product.items()}
        dataset = np.repeat([0, 1, 2], [12, 15, 1])
        with patch.dict(ca.sr.DENS, dict(zip(ca.se.DS, (24, 30, 2), strict=True))):
            result = ca._summarize(stacked, fields, names, anchors, dataset, np.full(28, 2))
        self.assertEqual(result['pooled_observed'].shape, (3, 1, 2, 2, 12, 6))
        self.assertEqual(result['joint_wins'].shape, (1, 2, 2, 12, 24))
        self.assertEqual(result['readout_wins'].shape, (1, 2, 12, 12, 24))
        self.assertFalse(result['wins'][2].any())
        np.testing.assert_array_equal(result['pooled_observed'][:, 0, 0, 0, ca.W, 0], [12, 15, 1])
        self.assertTrue(np.isnan(result['omit'][-1]).all())
