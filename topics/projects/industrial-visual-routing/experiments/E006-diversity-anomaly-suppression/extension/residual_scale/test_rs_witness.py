"""Synthetic CPU verification for P25 switch witness calibration and uncertainty."""

import unittest
from pathlib import Path
import tempfile

import numpy as np

from extension.residual_scale import rs_witness as w
from statistics6 import _prepare, calibrate
from stats_bootstrap6 import groups_for, row_weights


def sample(name, gold=0, micro=False, group=None):
    return dict(id=name, group_id=group or name, category='product', gold=gold, micro=micro)


class WitnessTests(unittest.TestCase):
    def setUp(self):
        self.lo, self.hi = w.ENDPOINTS[:2]
        self.case = w.Witness('W1', 'P4', self.lo, self.hi, 2.)
        self.header = 'code,signal,low,high,t,note\n'
        self.line = f'W1,P4,{self.lo},{self.hi},2,现场\n'

    def test_representative_input(self):
        raw = ('\ufeff' + self.header + self.line).encode('utf-8')
        self.assertEqual(w.parse(raw), (self.case,))
        malformed = (self.header, self.header + 2 * self.line, self.header + self.line.replace(',2,', ',inf,'),
                     self.header + self.line.replace(',P4,', ',p4,'), self.header + self.line.replace('W1,', 'AP192,'),
                     self.header + self.line.replace(self.lo, 'unknown'),
                     self.header + ''.join(self.line.replace('W1', f'W{i}') for i in range(37)))
        for text in malformed:
            with self.subTest(text=text[:200]), self.assertRaises(ValueError):
                w.parse(text.encode('utf-8'))
        self.assertEqual(w.parse((self.header + self.line.replace(self.hi, self.lo)).encode('utf-8'))[0].high,
                         self.lo)

    def test_switch_assigns_ties_to_high_and_matches_controls(self):
        samples = [sample(f'c{i}') for i in range(3)]
        scores = np.zeros((3, len(w.assess.ARMS)))
        scores[:, w.assess.ARMS.index(self.lo)] = [1., 2., 3.]
        scores[:, w.assess.ARMS.index(self.hi)] = [4., 5., 6.]
        axes = {k: np.array([1.9, 2., 2.1]) for k in (*w.SIGNALS, 'MS1339', 'MS0025', 'MS1266')}
        refs = {k: scores[:, w.assess.ARMS.index(k)] for k in w.CONTROLS}
        q, x = w.switched((samples, scores), (list(samples), axes, refs), (self.case,))
        self.assertEqual(q, samples)
        np.testing.assert_array_equal(x[:, -1], [1., 5., 6.])
        np.testing.assert_array_equal(x[:, :-1], np.stack(list(refs.values()), axis=1))
        with self.assertRaisesRegex(ValueError, 'sample order'):
            w.switched((samples, scores), (samples[::-1], axes, refs), (self.case,))
        refs[w.AP] = np.ones(3)
        with self.assertRaisesRegex(ValueError, 'control score mismatch'):
            w.switched((samples, scores), (samples, axes, refs), (self.case,))

    def test_best_control_changes_in_each_draw(self):
        n = len(w.CONTROLS)
        fp = np.full((3, n + 1), 99.)
        auc = np.full((3, n + 1), .1)
        fp[:, :2] = [[6, 7], [8, 3], [5, 7]]
        fp[:, -1] = [6, 5, 4]
        auc[:, :2] = [[.5, .6], [.7, .5], [.4, .6]]
        auc[:, -1] = [.7, .6, .8]
        a, b = w.best_intervals('VisA', (self.case,), {'fp': fp, 'auroc': auc})
        self.assertEqual((a['delta'], a['reference_arms']), (0., w.CONTROLS[0]))
        np.testing.assert_allclose([a['low'], a['high']], np.quantile([2., -1.], [.025, .975]))
        self.assertAlmostEqual(b['delta'], .1)
        self.assertEqual(b['reference_arms'], w.CONTROLS[1])
        np.testing.assert_allclose([b['low'], b['high']], np.quantile([-.1, .2], [.025, .975]))

    def test_same_dataset_draw_intersection_and_cross_dataset_minimum(self):
        n = len(w.CONTROLS)
        x = np.zeros((4, n + 1))
        values = {k: x.copy() for k in ('micro_tp', 'fp', 'auroc')}
        values['micro_tp'][:, -1] = 1
        values['micro_tp'][1, 0] = 1
        values['fp'][2, -1] = 1
        values['auroc'][3, -1] = -w.AUC_TOLERANCE
        got = w.draw_passes('VisA', values, None)
        np.testing.assert_array_equal(got[:, 0, 0], [True, False, False, True])
        np.testing.assert_array_equal(got[:, 0, 1], [True, True, False, True])
        reversed_draw_order = got[[0, 3, 2, 1]]
        controls, groups, minimum = w.pass_tables((self.case,),
                     dict(VisA=got, MVTec=reversed_draw_order, KSDD2=np.ones_like(got)))
        self.assertEqual(len(controls), 3*n)
        self.assertEqual([r['passing_draws'] for r in groups if r['group'] == 'all24'], [1, 1, 3])
        row = next(r for r in minimum if r['group'] == 'all24')
        self.assertEqual((row['observed_all_datasets'], row['min_passing_draws'], row['lowest_datasets']),
                         (1, 1, 'VisA|MVTec'))

    def test_recalibration_and_exact_weighted_ap_ties(self):
        names = (*w.CONTROLS, self.case.code, 'W2')
        cal_q = [sample(f'c{i}') for i in range(4)]
        test_q = [sample('t1'), sample('t2', 1, True), sample('t3'), sample('t4', 1, True),
                  sample('t5', 1, False, group='mixed'), sample('t6', group='mixed')]
        old = np.asarray([1., 3., 1., 2., 0., 0.])
        same = np.asarray([1., 2., 1., 3., 0., 0.])
        better = np.asarray([1., 2., 1., 3., 4., 0.])
        test_scores = np.column_stack((*(old for _ in w.CONTROLS), same, better))
        cal_scores = np.broadcast_to(np.arange(4, dtype=np.float64)[:, None], (4, len(names)))
        cal = _prepare('KSDD2', 'cal', cal_q, cal_scores, names, None)
        test = _prepare('KSDD2', 'test', test_q, test_scores, names, None)
        cuts = calibrate('KSDD2', cal_q, cal_scores, arm_ids=names)
        draws, _ = w.stats.evaluate(cal, test, cuts.cuts, 0, len(names), reps=24)
        values = dict(zip(w.METRICS, draws, strict=True))
        self.assertGreater(len(set(values['micro_tp'][:, 0])), 1)

        # Perturb only bootstrap estimates for pairs that are mathematically tied.
        # Exact weighted score-tie comparison must ignore those numerical jitters.
        raw = values['ap'].copy()
        expected = []
        tc = groups_for([r['group_id'] for r in test.samples], test.labels)
        tr = np.random.default_rng(np.random.SeedSequence(w.stats.SEED).spawn(2)[1])
        for j, weights in enumerate(row_weights(tc, tr, 0, len(raw))):
            left, tie, right = (w.exact_ap(np.repeat(x, weights), np.repeat(test.labels > 0, weights))
                                for x in (old, same, better))
            expected.append([tie > left, right > left])
            if j and left == tie:
                raw[j, -2] += 5.e-15
        self.assertGreater(np.count_nonzero(raw != values['ap']), 0)
        np.testing.assert_array_equal(w.ap_wins(test, raw)[:, :, 0], expected)

    def test_written_receipt_detects_changes(self):
        with tempfile.TemporaryDirectory(prefix='rs-witness-') as temp:
            p = Path(temp) / 'sample.csv'
            recorded = w.written(p, b'abc', False)
            self.assertEqual(recorded, w.written(p, b'abc', True))
            with self.assertRaisesRegex(ValueError, 'witness file changed'):
                w.written(p, b'abd', True)
            self.assertEqual(p.read_bytes(), b'abc')


if __name__ == '__main__':
    unittest.main()
