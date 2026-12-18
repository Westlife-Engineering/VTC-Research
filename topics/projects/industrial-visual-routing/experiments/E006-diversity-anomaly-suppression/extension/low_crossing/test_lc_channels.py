"""Synthetic checks for same-gate support, paired effects, and preset windows."""
from types import SimpleNamespace
import unittest

import numpy as np

import lc_channels as c


class ChannelTest(unittest.TestCase):
    def test_native_support_and_full_position_join(self):
        complete = np.array([
            [0, 0, 0, 0],
            [1, 1, 1, 1],
            [0, 1, 1, 0],
            [1, 1, 0, 0],
            [1, 0, 0, 1],
            [0, 0, 1, 0],
        ], dtype=bool)
        strong = complete.copy()
        strong[1, 3] = False
        raw = complete.copy()
        raw[0, 0] = True
        s, l, w = 6, 4, 2
        risk, mask = 1, 1
        offsets = np.arange(l, dtype=np.int64) * s + mask * l * s
        coords = offsets + np.arange(s)[:, None]
        flat = coords.T.ravel()
        conditions = 128 * complete.astype(np.uint16) + 512 * strong.astype(np.uint16)
        row = dict(change=np.r_[0, flat],
                   decisions=np.r_[np.uint64(0), np.where(raw.T.ravel(), c.RAW24, np.uint64(0))],
                   conditions=np.r_[0, conditions.T.ravel()])
        keys = np.sort(coords[complete] + risk * w * l * s)
        ids = np.full(complete.shape, -1, dtype=np.int32)
        ids[complete] = np.searchsorted(keys, coords[complete] + risk * w * l * s)
        n = len(keys)
        strong_positions = np.zeros(n, dtype=bool)
        strong_positions[ids[complete]] = strong[complete]
        observed = np.ones(n, dtype=bool)
        observed[ids[1, 1]] = False
        majority = np.full(n, 1200)
        majority[ids[1, 3]] = 999
        view = SimpleNamespace(study=SimpleNamespace(rows=[None, row], s=s, l=l, w=w),
                               ranges=keys, strong=strong_positions, observed=observed,
                               pop=SimpleNamespace(weak=majority), strict=observed & (majority > 1000))
        sample = c.cell(view, risk, mask, np.arange(s), (0, 1, 2, 3))
        np.testing.assert_array_equal(sample.ids, ids)
        np.testing.assert_array_equal(sample.common(), ids[1:2])
        counts = c.support_columns(sample.support())
        self.assertEqual(counts['raw24_union'], 6)
        self.assertEqual(counts['raw24_only_reference'], 1)
        self.assertEqual(counts['complete24_union'], 5)
        self.assertEqual(counts['complete24_intersection'], 1)
        self.assertEqual(counts['complete24_only_reference'], 0)
        self.assertEqual(counts['complete24_only_test'], 1)
        for label in ('strong24', 'original30', 'majority24', 'majority30'):
            self.assertEqual(counts[label + '_intersection'], 0)

    def test_differences_signed_before_aggregation(self):
        v = np.array([[10, 11, 13, 18], [8, 1, 6, 8], [7, 7, 7, 7]], dtype=np.uint32)
        actual = c.difference(v)
        for values, expected in zip(actual, ([1, -7, 0], [3, -2, 0], [8, 0, 0], [4, 9, 0]), strict=True):
            np.testing.assert_array_equal(values, expected)
        self.assertEqual(c.distribution(actual[0], 0),
                         dict(positions=3, positive=1, negative=1, tied=1, median=0., mean=-2.))
        self.assertEqual(c.distribution(np.array([1e-15, 0, -1e-15]), c.EPSILON)['tied'], 3)
        self.assertEqual(c.distribution(np.array([]), 0)['median'], '')

    def test_window_keeps_empty_and_requires_whole_window_coverage(self):
        axis = np.array([.1, .2, .4, .8, np.inf])
        self.assertEqual(c.state_bounds(axis, .2, .21), slice(1, 3))
        self.assertEqual(c.state_bounds(axis, .21, .21), slice(2, 3))
        self.assertEqual(c.state_label(axis, 0)['t_open'], '-inf')
        self.assertEqual(c.state_label(axis, 4)['t_closed'], '+inf')
        yes = np.array([True, True])
        partial = np.array([True, False])
        margin = {d: np.array([[2., .3, .4], [1., .2, .5]]) for d in c.DATASETS[:2]}
        calls = []

        def intersection(ids):
            calls.append(list(ids))
            return {**{d + '_primary': 1001 for d in c.DATASETS}, 'primary_intersection': 1001,
                    **{d + '_public': 999 for d in c.DATASETS}, 'public_intersection': 999}

        view = SimpleNamespace(pop=SimpleNamespace(weak=np.array([1200, 1300])),
                               weak=np.array([1050, 1100]), intersection=intersection,
                               study=SimpleNamespace(margin=margin))
        all_full = c.arm_window(view, np.array([0, 1]), (yes, yes, yes, yes, yes, yes))
        self.assertEqual(all_full['primary_intersection'], 1001)
        self.assertEqual(all_full['primary_intersection_over_half'], 1)
        self.assertEqual(all_full['public_intersection'], 999)
        self.assertEqual(all_full['public_intersection_over_half'], 0)
        self.assertEqual(all_full['VisA_least_AUROC'], .4)
        missing_public = c.arm_window(view, np.array([0, 1]), (yes, yes, yes, partial, yes, partial))
        self.assertEqual(missing_public['public_intersection'], '')
        self.assertEqual(missing_public['primary_intersection'], 1001)
        missing_full = c.arm_window(view, np.array([0, -1]), (yes, partial, partial, partial, partial, partial))
        self.assertEqual(missing_full['all_raw24'], 1)
        self.assertEqual(missing_full['primary_intersection'], '')
        self.assertEqual(len(calls), 2)

    def test_consistency_requires_evaluable_improvements_in_both_windows(self):
        rows = {}
        for n, (name, *_) in enumerate(c.WINDOWS):
            for cut in (None, *c.CUTS):
                for arm, score in zip(c.ARMS, (1001, 1003, 1002 - 2 * n, 1005), strict=True):
                    rows[name, cut, arm] = dict(primary_intersection=score,
                                               public_intersection='' if n and arm == 'both' else score - 2,
                                               all_strong24=int(arm == 'both'))
        result = {(r['cp31'], r['arm'], r['panel']): r for r in c.consistency(rows, {})}
        self.assertEqual(result['all', 'calibration', 'primary']['both_improved'], 1)
        self.assertEqual(result['all', 'test', 'primary']['both_improved'], 0)
        self.assertEqual(result['all', 'both', 'public']['both_improved'], '')
        self.assertEqual(result['all', 'both', 'primary']['candidate_all_strong24_in_both'], 1)

    def test_bottlenecks_report_ties_and_empty(self):
        rates = np.array([[1, 1, 2], [2, 1, 1], [3, 1, 2], [1, 1, 2]])
        view = SimpleNamespace(pop=SimpleNamespace(rates=rates), rates=rates)
        rows = list(c.bottlenecks(view, np.array([[0, 1, 2, 3]]), {}))
        self.assertEqual(rows[0]['reference_minimum'], 'VisA+MVTec')
        self.assertEqual(rows[0]['candidate_minimum'], 'MVTec+KSDD2')
        empty = list(c.bottlenecks(view, np.empty((0, 4), dtype=int), {}))
        self.assertEqual(len(empty), 6)
        self.assertTrue(all(r['positions'] == 0 and r['candidate_minimum'] == '' for r in empty))


if __name__ == '__main__':
    unittest.main()
