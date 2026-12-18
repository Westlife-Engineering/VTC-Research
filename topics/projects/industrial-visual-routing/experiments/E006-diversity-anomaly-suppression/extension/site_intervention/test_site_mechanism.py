"""CPU-only witnesses for the P17 mechanism calculations and input joins."""

import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import site_mechanism as m
from common6 import keyset
from contract6 import packet
from site_session import REPLY


def sample(j, truth, category='surface', dataset='KSDD2'):
    return dict(id=f'synthetic-{j}', group_id=f'group-{j}', sha256=f'image-{j}',
                pixel_sha=f'pixels-{j}', revision='mock', source=dataset, split='test',
                category=category, gold=int(truth != 'normal'), micro=truth == 'micro')


def response_fixture():
    query = tuple(sample(j, label, cat, 'VisA') for j, (label, cat) in enumerate(
        (('normal', 'a'), ('micro', 'a'), ('other', 'a'), ('normal', 'b'), ('micro', 'b'))))
    categories = np.array([s['category'] for s in query])
    scores = np.zeros((len(query), len(m.plan.SCORED)))
    scores[:, m.TEST_ARM_COLUMNS[m.BASE]] = [-2, 1, 3, 2, .25]
    scores[:, len(m.ALL):] = np.array([-1, 2, -2, 1, .5])[:, None]
    cuts = {cat: {a: 0. for a in m.plan.SCORED} for cat in ('a', 'b')}
    cuts['a'].update({m.BASE: 1., **dict.fromkeys(m.ARMS, 1.5)})
    cuts['b'].update({m.BASE: .5, **dict.fromkeys(m.ARMS, .5)})
    refs = {'a': np.tile(np.r_[1., np.full(len(m.ARMS), 1.5)], (2, 1)),
            'b': np.tile(np.r_[0., np.full(len(m.ARMS), 3.)], (3, 1))}
    z = np.array([0., 2., 5., 3., 1.])
    return m.Responses('VisA', query, scores, categories, m.truth_labels(query), z, z >= 2., cuts, refs, ())


def trace_fixture():
    s = sample(0, 'micro')
    s['target'] = [[0, 192, 193], [2., 1., 7.]]
    ap = -np.arange(576, dtype=np.float32)
    signal = ap.astype(np.float64)
    orders, diag = m.routes.choose(ap, signal)
    base = m.routes.ap192_order(ap)
    prefix = {k: s[k] for k in ('source', 'category', 'id', 'split', 'group_id')}
    prefix.update(image=s['sha256'], phase='test', mapping='positions', bank='bank', library='library')

    def answer(order):
        selected = sorted(order.tolist())
        value = float(sum(selected) % 7)
        reply = dict.fromkeys(REPLY, 'same answer')
        reply.update(s=value, yes=value, no=0., selected=selected, selection_order=order.tolist())
        return reply

    prior = dict(prefix, run='prior', stamp='base', outputs={m.BASE: answer(base)},
                 signals={'ap192': packet(ap)})
    site = dict(prefix, run='site', experiment='stamp', held=None, diagnostics=diag,
                ancestry={'e006': dict(run='prior', sha='prior-sha')},
                baseline=dict(order=base.tolist(), ap=packet(ap), signal=packet(signal), top6=6),
                outputs={a: answer(o) for a, o in orders.items()},
                same_sets={'aliases': {a: d['same_set_as'] for a, d in diag.items()}})
    values = np.zeros(len(m.plan.SCORED))
    values[m.TEST_ARM_COLUMNS[m.BASE]] = prior['outputs'][m.BASE]['s']
    values[len(m.ALL):] = [site['outputs'][a]['s'] for a in m.ARMS]
    cuts = dict.fromkeys(m.plan.SCORED, -1.)
    cuts['SITE_1_critical_ap'] = values[m.TEST_ARM_COLUMNS['SITE_1_critical_ap']]
    return s, prior, site, values, cuts


class MechanismTests(unittest.TestCase):
    def test_normal_anchor_joins_by_held_image_and_p1_raw_response(self):
        from response_plan import ARMS as p1_arms

        refs = [dict(sample(i, 'normal'), split='dev') for i in range(2)]
        holder = [(s, i) for i, s in enumerate(refs)]
        p1 = Path('/mock/p1/accepted.json')
        p1_idx = p1.with_name('index.json')
        normal = Path('/mock/p17')
        p1_scores = np.zeros((len(refs), len(p1_arms)))
        p1_scores[:, p1_arms.index(m.BASE)] = [1., 2.]
        scores = np.full((len(refs), len(m.ARMS)), 3.)
        ap = -np.arange(576, dtype=np.float32)
        order = m.routes.ap192_order(ap).tolist()
        p1_index, site_index, raw = {}, {}, {}
        for s, i in holder:
            key = m.plan.reference_key(s, i)
            p1_index[key], site_index[key] = {'sha': f'old-{i}'}, {'sha': f'new-{i}'}
            membership = m.normal_membership(s, refs, i)
            image = dict(s, image=s['sha256'], mapping='position', library='library')
            b = p1_scores[i, p1_arms.index(m.BASE)]
            reply = dict(s=b, yes=b, no=0., selection_order=order, selected=sorted(order))
            raw[f'old-{i}'] = dict(image, experiment='P1', run='p1', excluded=i,
                                   membership=membership['membership'], template=membership['template'],
                                   outputs={m.BASE: reply})
            raw[f'new-{i}'] = dict(image, phase='normal', run='p17', experiment='P17', held=i, normal=membership,
                                   ancestry={'p1': dict(run='p1', sha=f'old-{i}')},
                                   baseline=dict(order=order, ap=packet(ap)),
                                   outputs={a: dict(s=3.) for a in m.ARMS})
        receipt = dict(phase='normal_loo', run='p1', arms=list(p1_arms), stamp='P1', index_sha256='sha',
                       products={'KSDD2/surface': dict(library='library')})
        files = {p1: receipt, p1_idx: p1_index}
        with (patch('response_audit.responses', return_value=p1_scores),
              patch.object(m.plan, 'products', return_value={('KSDD2', 'surface'): refs}),
              patch.object(m.plan, 'identities', return_value=holder),
              patch.object(m.site_accept, 'load_scores', return_value=(refs, scores)),
              patch.object(m.site_accept, 'load_index', return_value=site_index),
              patch.object(m, 'pinned_receipt', return_value=p1),
              patch.object(m, 'run_dir', return_value=normal),
              patch.object(m, 'hashfile', return_value='sha'),
              patch.object(m, 'source', return_value={}),
              patch.object(m, 'load', side_effect=files.__getitem__),
              patch.object(m, 'read_row', side_effect=lambda r: raw[r['sha']])):
            references, _ = m.expected_normal('KSDD2', 'P17', {})
            np.testing.assert_array_equal(references['surface'][:, 0], [1., 2.])
            np.testing.assert_array_equal(m.normal_offsets(references)['surface'], np.full(len(m.ARMS), 1.5))
            raw['old-0']['outputs'][m.BASE]['s'] = 2.
            with self.assertRaisesRegex(ValueError, 'wrong signed P1 AP192 holdout'):
                m.expected_normal('KSDD2', 'P17', {})

    def test_response_matrices_use_paired_normal_and_cut_offsets(self):
        response = response_fixture()
        with patch.object(m, '_responses', return_value=(response, 'base')):
            a = m.response_matrices('VisA', 'stamp', 'a')
            b = m.response_matrices('VisA', 'stamp', 'b')
        self.assertEqual(a['arms'], m.ARMS)
        self.assertEqual(a['ids'], ('synthetic-0', 'synthetic-1', 'synthetic-2'))
        self.assertEqual(a['score'].shape, (3, 56))
        np.testing.assert_array_equal(a['raw_delta'][:, 0], [1., 1., -5.])
        np.testing.assert_array_equal(a['normal_adjusted_delta'][:, 0], [.5, .5, -5.5])
        np.testing.assert_array_equal(a['cutoff_adjusted_delta'][:, 0], [.5, .5, -5.5])
        np.testing.assert_array_equal(a['ap192_alarm'], [False, False, True])
        np.testing.assert_array_equal(a['alarm'][:, 0], [False, True, False])
        np.testing.assert_array_equal(b['raw_delta'][:, 0], [-1., .25])
        np.testing.assert_array_equal(b['normal_adjusted_delta'][:, 0], [-4., -2.75])
        np.testing.assert_array_equal(b['cutoff_adjusted_delta'][:, 0], [-1., .25])
        np.testing.assert_array_equal(b['alarm'][:, 0], [True, False])
        self.assertEqual(m.reference_summary(response)[56]['images'], 3)
        with self.assertRaisesRegex(ValueError, 'unknown P17 product'):
            response.matrices('absent')

    def test_raw_geometry_matches_membership_and_area(self):
        s, prior, site, values, cuts = trace_fixture()
        receipts = ({'sha': 'site-sha'}, {'sha': 'prior-sha'})
        with patch.object(m, 'read_row', side_effect=[site, prior]):
            mass, pairs, hot, same, (area, total) = m.trace_image(s, values, cuts, receipts, 'stamp', 'base')
        c = m.ARMS.index('SITE_1_critical_ap')
        p = m.ARMS.index('SITE_1_placebo_ap')
        self.assertEqual(mass[c, 2:].tolist(), [0., -192., 192.])
        self.assertEqual(pairs[p].tolist(), [[1., 1.], [1., 1.]])
        self.assertEqual(hot[0, :2].tolist(), [1, 3])
        self.assertEqual(hot[c + 1, :2].tolist(), [0, 2])
        self.assertGreater(same[c, 0], 0)
        self.assertGreater(same[c, 2], 0)
        self.assertEqual(same[c, 4], 0)
        self.assertEqual(total, 10.)
        self.assertEqual(area[0], 2.)
        self.assertEqual(area[c + 1], 1.)

    def test_original_raw_answer_and_position_are_checked(self):
        s, prior, site, values, cuts = trace_fixture()
        receipts = ({'sha': 'site-sha'}, {'sha': 'prior-sha'})
        prior['outputs'][m.BASE]['s'] += 1.
        with patch.object(m, 'read_row', side_effect=[site, prior]):
            with self.assertRaisesRegex(ValueError, 'AP192 raw score'):
                m.trace_image(s, values, cuts, receipts, 'stamp', 'base')

    def test_same_set_can_change_alarm_but_must_match_full_answer(self):
        _, prior, site, values, cuts = trace_fixture()
        trace = m.verify_same(site['outputs'], prior, site, values, cuts)
        arm = 'SITE_1_critical_ap'
        j = m.ARMS.index(arm)
        self.assertGreater(trace[j, 0], 0)
        self.assertGreater(trace[j, 2], 0)
        site['outputs'][arm]['generated_ids'] = [999]
        with self.assertRaisesRegex(ValueError, 'identical sets returned differing answers'):
            m.verify_same(site['outputs'], prior, site, values, cuts)

    def test_mask_rescue_and_loss_are_counted_in_both_directions(self):
        data = m.coverage_summary(np.array([1., 1., 0., 4.]), np.array([0., 3., 1., 4.]),
                                  np.array([4., 4., 2., 8.]), np.array([1, 1, 0, 0], dtype=bool),
                                  np.array([0, 0, 1, 1], dtype=bool))
        self.assertEqual(data['rescued'], 2)
        self.assertEqual(data['lost'], 2)
        self.assertEqual(data['rescued_with_more_mask'], 1)
        self.assertEqual(data['rescued_with_less_mask'], 1)
        self.assertEqual(data['lost_with_less_mask'], 1)
        self.assertEqual(data['lost_with_same_mask'], 1)
        self.assertEqual(data['mask_coverage_on'], 1)
        self.assertEqual(data['mask_coverage_off'], 1)
        self.assertAlmostEqual(data['mean_mask_fraction_delta'], -.1875)

    def test_aggregate_uses_pooled_images_and_keeps_empty_strata(self):
        r = response_fixture()
        n, a = len(r.query), len(m.ARMS)
        trace = dict(mass=np.ones((n, a, len(m.MASS_FIELDS))), pairs=np.zeros((n, a, 2, 2)),
                     retained=np.zeros((n, a + 1, len(m.routes.K)), dtype=int),
                     same=np.zeros((n, a, len(m.SAME_FIELDS)), dtype=int),
                     area=np.zeros((n, a + 1)), total=np.asarray(r.truth == 'micro', dtype=float))
        with patch.object(m, '_responses', return_value=(r, 'base')), patch.object(m, 'trace_test', return_value=trace):
            tables = m.tables('VisA', 'stamp')
        self.assertEqual(set(tables), {'site_geometry', 'site_response', 'site_same_set', 'site_micro_coverage',
                                       'site_normal_reference', 'site_mechanism_sources'})
        self.assertEqual(len(tables['site_response']), 3 * 3 * 4 * a)
        self.assertEqual(len(tables['site_micro_coverage']), 3 * 3 * a)
        self.assertTrue(all(row['dataset'] == 'VisA' for rows in tables.values() for row in rows))
        indexed = {(r['category'], r['risk'], r['truth'], r['arm']): r for r in tables['site_response']}
        all_rows = indexed['ALL', 'all', 'all', m.ARMS[0]]
        self.assertEqual(all_rows['images'], n)
        self.assertEqual((all_rows['alarm_on'], all_rows['alarm_off']), (1, 1))
        self.assertAlmostEqual(all_rows['raw_delta_mean'], -0.75)
        empty = indexed['a', 'low', 'micro', m.ARMS[0]]
        self.assertEqual((empty['images'], empty['arm_alarm'], empty['alarm_rate'], empty['raw_delta_mean']),
                         (0, 0, '', ''))
        geom = {(r['category'], r['risk'], r['truth'], r['arm']): r for r in tables['site_geometry']}
        placebo = geom['ALL', 'all', 'all', 'SITE_3_placebo_ap']
        critical = geom['ALL', 'all', 'all', 'SITE_3_critical_ap']
        self.assertEqual(placebo['placebo_pairs'], 3 * n)
        self.assertEqual(placebo['placebo_ap_abs_error_mean'], 0.)
        self.assertEqual(critical['placebo_ap_abs_error_mean'], '')
        self.assertEqual(placebo['top6_possible'], 6 * n)

    def test_ksdd2_cross_checks_historical_risk_and_membership(self):
        query = tuple(sample(j, 'normal' if j < 2 else 'other') for j in range(6))
        ap192 = np.array([0., 0., 1., 2., 3., 3.])
        z = np.array([2., 0., 2., 2., 1., 1.])
        high = z >= 2.
        expected = {i: query[i]['id'] for i in (4, 5)}
        rows = [dict(dataset='KSDD2', category='surface', row=str(i), keyset=keyset(query),
                     truth='normal' if i < 2 else 'other', high=str(int(high[i])), ap192=str(ap192[i]),
                     midrank=str([1.5, 1.5, 1., 2., 3.5, 3.5][i]), bin_2=str(int(i >= 4)))
                for i in range(len(query))]
        masks = np.tile(high, (5, 1))
        out = m.verify_ksdd2_witness(query, ap192, z, rows, masks, expected)
        self.assertEqual([r['image_id'] for r in out], list(expected.values()))
        rows[-1]['midrank'] = '4.0'
        with self.assertRaisesRegex(ValueError, 'rank stratum differs'):
            m.verify_ksdd2_witness(query, ap192, z, rows, masks, expected)

    def test_ranking_ties_and_deletion_retain_original_alarms(self):
        labels = np.array(['normal', 'normal', 'micro', 'other', 'other'])
        scores = np.array([1., 3., 3., 2., 0.])
        ids = ('zero', 'one', 'two', 'three', 'four')
        scores_all = np.tile(scores[:, None], (1, len(m.ARMS)))
        matrix = dict(truth=labels, ids=ids, ap192_score=scores, score=scores_all,
                      ap192_alarm=scores > 2., alarm=scores_all > 1.)
        witnesses = [dict(row=j, image_id=ids[j]) for j in (3, 4)]
        out = m.deletion_influence(matrix, witnesses)
        base = {r['omitted_rows']: r for r in out if r['arm'] == m.BASE}
        self.assertEqual(len(out), 4 * 57)
        self.assertAlmostEqual(base['']['ap'], (0.5 + 2/3 + 3/5) / 3)
        self.assertAlmostEqual(base['']['auroc'], 2.5 / 6)
        self.assertAlmostEqual(base['3+4']['ap'], .5)
        self.assertAlmostEqual(base['3+4']['auroc'], .75)
        self.assertEqual(base['3+4']['tp'], 1)
        self.assertEqual(base['3+4']['fp'], 1)
        self.assertEqual(base['3+4']['positives'], 1)
        self.assertEqual(base['3+4']['negatives'], 2)
        self.assertTrue(all(r['ap_delta_vs_ap192'] == 0. for r in out))


if __name__ == '__main__':
    unittest.main()
