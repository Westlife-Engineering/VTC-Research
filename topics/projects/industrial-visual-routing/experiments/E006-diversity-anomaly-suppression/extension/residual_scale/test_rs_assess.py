"""CPU tests of P25 static matrices, paired resampling and point screens."""

from fractions import Fraction
from itertools import product
import unittest

import numpy as np

from extension.residual_scale import rs_assess as assessment, rs_effects as effects
from statistics6 import _prepare, calibrate


def sample(sid, category, gold, micro=False):
    return dict(id=sid, group_id=sid, category=category, gold=gold, micro=micro, texture='high')


class StaticAssessmentTests(unittest.TestCase):
    def test_endpoint_inventory(self):
        families = effects.comparisons()
        self.assertEqual({k: len(v) for k, v in families.items()},
                         dict(adjacent=170, AP192=86, same_state_lambda4=81, same_lambda_off=68))
        self.assertEqual(len(assessment.ARMS), 302)
        self.assertEqual(len(effects.ENDPOINTS), 86)
        self.assertEqual(sum(a in assessment.BASE for a in effects.ENDPOINTS), 15)
        self.assertEqual(sum(s['lam'] == 0 for s in effects.SPECS.values()), 1)
        for edges in families.values():
            self.assertEqual(len(edges), len(set(edges)))
            self.assertTrue(all(a != b and a in assessment.ARMS and b in assessment.ARMS for a, b in edges))
        for high, low in families['adjacent'][::2]:
            self.assertIn((low, high), families['adjacent'])
            u, v = effects.SPECS[high], effects.SPECS[low]
            axis = (0., *effects.LEVELS)
            self.assertEqual(axis.index(u['lam']) - axis.index(v['lam']), 1)
            if low != effects.ZERO:
                self.assertEqual((u['b'], u['c']), (v['b'], v['c']))
        self.assertEqual(sum(a == effects.ZERO for a, _ in families['adjacent']), 5)
        for arm, ref in families['same_state_lambda4']:
            a, b = effects.SPECS[arm], effects.SPECS[ref]
            self.assertEqual((a['b'], a['c'], b['lam']), (b['b'], b['c'], 4.))
        for arm, ref in families['same_lambda_off']:
            a, b = effects.SPECS[arm], effects.SPECS[ref]
            self.assertEqual((a['lam'], 'off', 'base'), (b['lam'], b['b'], b['c']))

    def test_join_preserves_witness_names_and_rejects_misalignment(self):
        q = [dict(id='1'), dict(id='2')]
        old = np.arange(2 * len(assessment.BASE), dtype=np.float64).reshape(2, -1)
        fresh = np.column_stack((old[:, :len(assessment.ALL)], np.ones((2, 71))))
        rows, scores = assessment.join((q, old), (q.copy(), fresh))
        self.assertEqual(rows, q)
        for a in assessment.rs_routes.ANCHORS:
            np.testing.assert_array_equal(scores[:, assessment.ARMS.index(a)], old[:, assessment.BASE.index(a)])
        np.testing.assert_array_equal(scores[:, len(assessment.BASE):], fresh[:, len(assessment.ALL):])
        with self.assertRaises(ValueError):
            assessment.join((q, old), (q[::-1], fresh))
        fresh[0, 0] += .5
        with self.assertRaises(ValueError):
            assessment.join((q, old), (q, fresh))
        fresh[0, 0] = old[0, 0]
        fresh[-1, -1] = np.nan
        with self.assertRaises(ValueError):
            assessment.join((q, old), (q, fresh))

    def test_transfer_directions_and_strict_cutoff(self):
        q = [sample('a', 'x', 1, True), sample('b', 'x', 0), sample('c', 'y', 1), sample('d', 'y', 0)]
        scores = np.array([[2., 1.], [2., 2.], [0., 2.], [1., 0.]])
        cuts = {cat: {'a': 1., 'b': 1.} for cat in ('x', 'y')}
        total, by_product = effects.transfer_tables('VisA', ('a', 'b'), q, scores, cuts,
                                                   {'adjacent': [('a', 'b'), ('b', 'a')]})
        self.assertEqual(len(total), 2)
        self.assertEqual(len(by_product), 4)
        self.assertEqual((total[0]['micro_tp_plus'], total[0]['tp_minus'], total[0]['fp_both'],
                          total[0]['fp_neither'], total[0]['high_texture_fp_n']), (1, 1, 1, 1, 2))
        self.assertEqual(total[0]['score_changed'], 3)
        self.assertEqual(total[0]['micro_tp_plus'], total[1]['micro_tp_minus'])
        self.assertEqual(total[0]['tp_minus'], total[1]['tp_plus'])
        self.assertEqual([row['micro_tp_n'] for row in by_product], [1, 0, 1, 0])

    def test_resampling_uses_identical_draws_in_slices(self):
        arms = ('a', 'b', 'alias')
        cal = [sample(f'c{i}', 'x', 0) for i in range(8)]
        test = [sample(f't{i}', 'x', i < 6, i < 3) for i in range(10)]
        c = np.array([[-i, -i / 2, -i] for i in range(8)], dtype=float)
        t = np.array([[i - 4, (i % 3) - 1, i - 4] for i in range(10)], dtype=float)
        for rows, split in ((cal, 'cal'), (test, 'test')):
            for r in rows:
                r['split'] = split
                r['source'] = 'KSDD2'
        cuts = calibrate('KSDD2', cal, c, arm_ids=arms)
        cal_data = _prepare('KSDD2', 'cal', cal, c, arms, None)
        test_data = _prepare('KSDD2', 'test', test, t, arms, None)
        values, _ = assessment.stats.evaluate(cal_data, test_data, cuts.cuts, 0, 3, 2000)
        second, _ = assessment.stats.evaluate(cal_data, test_data, cuts.cuts, 1, 3, 2000)
        np.testing.assert_array_equal(values[:, :, 1:], second)
        np.testing.assert_array_equal(values[:, :, 0], values[:, :, 2])
        edges = {'adjacent': (('a', 'b'), ('b', 'a'), ('alias', 'a'), ('alias', 'b'))}
        draws = dict(zip(assessment.stats.METRICS, values, strict=True))
        pairs = list(assessment.stats.comparisons('KSDD2', arms, draws, edges))
        family = assessment._family_bands(pairs, effects.score_signatures('KSDD2', arms, c, t))
        self.assertEqual(len(family), len(assessment.stats.METRICS))
        for row in family:
            self.assertEqual((row['comparisons'], row['distinct_score_pairs'], row['joint_valid']), (4, 1, 2000))
        for metric, array in draws.items():
            p, reverse, alias, repeated = [row for row in pairs if row['metric'] == metric]
            self.assertAlmostEqual(p['low'], -reverse['high'], places=12)
            self.assertAlmostEqual(p['high'], -reverse['low'], places=12)
            d = array[:, 0] - array[:, 1]
            radius = np.quantile(abs(d[1:] - d[0]), .95)
            self.assertEqual(p['radius'], radius)
            self.assertEqual((alias['delta'], alias['score_identical'], repeated['distinct_score_pair']), (0., 1, 0))

    def test_controls_exact_ap_and_auroc_tolerance(self):
        q = [sample(str(i), 'x', i % 2 == 0) for i in range(4)]
        a = np.array([3., 3., 2., 0.])
        y = np.asarray([s['gold'] for s in q])
        self.assertEqual(effects.exact_ap(a, y), Fraction(7, 12))
        records = [dict(arm=arm, micro_tp=m, fp=f, tp=3, auroc=auc, ap=float(Fraction(7, 12)),
                        micro_at_05=m / 5, micro_lower=m + 1, fp_lower=f + 1, micro_upper=m - 1,
                        fp_upper=f) for arm, m, f, auc in (('a', 3, 1, .8 - 5.e-15), ('b', 2, 1, .8))]
        x = np.column_stack((a, a + 1))
        k, = effects.control_details('KSDD2', ('a', 'b'), q, x, records, ('a',), ('b',))
        self.assertEqual((k['passes'], k['exact_ap_delta']), (0, '0'))
        v, = effects.control_details('VisA', ('a', 'b'), q, x, records, ('a',), ('b',))
        self.assertEqual((v['passes'], v['eps_plus_minus'], v['same_fpr_micro_gain']), (1, 0, 1))
        records[0]['auroc'] = .8 - 2.e-14
        v, = effects.control_details('MVTec', ('a', 'b'), q, x, records, ('a',), ('b',))
        self.assertEqual(v['passes'], 0)

    def test_full_report_reconciles_all_edges_and_products(self):
        arms = assessment.ARMS
        q = [sample(f'{cat}{i}', cat, i < 2, i == 0) for cat, i in product(('x', 'y'), range(4))]
        scores = np.zeros((len(q), len(arms)))
        for j in range(len(arms)):
            scores[j % len(q), j] = 1.
        cuts = {cat: dict.fromkeys(arms, 0.) for cat in ('x', 'y')}
        families = effects.comparisons()
        totals, detail = effects.transfer_tables('VisA', arms, q, scores, cuts, families)
        estimate = np.zeros((len(assessment.stats.METRICS), assessment.stats.REPS + 1, len(arms)))
        masks = {'micro_tp': np.array([r['micro'] for r in q]), 'fp': np.array([not r['gold'] for r in q]),
                 'tp': np.array([r['gold'] for r in q])}
        for k, metric in enumerate(assessment.stats.METRICS):
            if metric in masks:
                estimate[k] = (scores[masks[metric]] > 0.).sum(axis=0)
        point = [dict(arm=a, **dict(zip(assessment.stats.METRICS, estimate[:, 0, j], strict=True)))
                 for j, a in enumerate(arms)]
        pairs = list(assessment.stats.comparisons('VisA', arms,
                     dict(zip(assessment.stats.METRICS, estimate, strict=True)), families))
        tables = dict(quality=point, paired=pairs, transfers=totals, by_product_transfers=detail)
        assessment._check_tables(tables, ('x', 'y'))
        pairs[0]['delta'] += 1.
        with self.assertRaises(ValueError):
            assessment._check_tables(tables, ('x', 'y'))

    def test_joint_summary_uses_same_endpoint_and_merges_equal_scores(self):
        arms = assessment.ARMS
        first, second, third = effects.ENDPOINTS[:3]
        values = np.arange(len(arms), dtype=float)[None, :]
        values[0, arms.index(second)] = values[0, arms.index(first)]
        signatures = {ds: effects.score_signatures(ds, arms, values, values) for ds in assessment.DS}
        controls = {}
        for ds in assessment.DS:
            controls[ds] = [dict(dataset=ds, arm=a, reference=b, same_fpr_micro_gain='1',
                                 passes=str(int(not (ds == 'MVTec' and a == third and b == 'CA_rank'))),
                                 **{case: '1' for case in effects.STRESS_CASES})
                            for a, b in product(effects.ENDPOINTS, effects.CONTROLS)]
        result = effects.joint_tables(arms, signatures, controls)
        grouped = {(r['arm'], r['group']): r for r in result['control_groups_joint']}
        self.assertEqual(len(grouped), 86 * 3)
        self.assertEqual((grouped[first, 'all24']['distinct_joint'], grouped[second, 'all24']['distinct_joint'],
                          grouped[third, 'all12']['joint'], grouped[third, 'all24']['joint']), (1, 0, 1, 0))
        self.assertEqual(grouped[second, 'all24']['first_matching_endpoint'], first)


if __name__ == '__main__':
    unittest.main()
