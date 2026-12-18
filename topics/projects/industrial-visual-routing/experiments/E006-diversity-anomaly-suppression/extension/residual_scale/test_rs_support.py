"""CPU-only synthetic checks of P25 support, joins, and byte verification."""

import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import common6
from extension.residual_scale import rs_support as support
from extension.residual_scale.rs_session import D1, witness_evidence
from extension.residual_scale.test_rs_runner import reply


def sample(key, split='test', gold=0, product='surface'):
    return dict(id=key, source='KSDD2', category=product, group_id='g-' + key, split=split,
                sha256='im-' + key, pixel_sha='pix-' + key, gold=gold, micro=bool(gold))


def arm_scores(values):
    return np.repeat(np.asarray(values, dtype=float)[:, None], len(support.ARMS), axis=1)


class GridTests(unittest.TestCase):
    def test_full_inventory_and_shared_zero(self):
        families = support.FAMILIES
        self.assertEqual({name: len(pairs) for name, pairs in families.items()}, support.PAIR_COUNTS)
        self.assertEqual(sum(support.ZERO in pair for pair in families['adjacent']), 10)
        self.assertEqual({right for _, right in families['zero']}, {support.ZERO})
        self.assertEqual({left for left, _ in families['zero']}, set(support.ARMS) - {support.AP, support.ZERO})
        adjacent = set(families['adjacent'])
        self.assertEqual(adjacent, {(right, left) for left, right in adjacent})
        catalog = support.pair_catalog(arm_scores([1, 2]))
        keys = [r['unordered_arm_pair'] for r in catalog if support.ZERO in (r['left'], r['right'])]
        self.assertEqual(len(set(keys)), 86)
        self.assertEqual(len({row['score_pair'] for row in catalog}), 1)
        self.assertTrue(all(row['score_alias'] for row in catalog))

    def test_set_order_and_answer_are_distinct_observations(self):
        orders = np.tile(np.arange(support.BUDGET), (3, 1))
        orders[1, :2] = [1, 0]
        orders[2, 0] = 575
        replies = [dict(reply(order), raw=raw, first_id=first, generated_ids=tokens)
                   for order, raw, first, tokens in zip(orders, ('No.', 'No.', 'YES, defect'),
                                                        (10, 10, 11), ([10], [10], [11, 12]), strict=True)]
        classes, first, tokens, texts, full = support.reply_classes(replies)
        self.assertEqual(classes.tolist(), [1, 1, 2])
        observed = support.pair_features(orders, first, tokens, texts, full,
                                         left=np.array([1, 2, 0]), right=np.array([0, 0, 2]))
        self.assertEqual(observed['common'].tolist(), [192, 191, 191])
        self.assertEqual(observed['first_divergent_step'].tolist(), [1, 1, 1])
        self.assertEqual(observed['shared_step_distance'].tolist(), [2, 0, 0])
        self.assertEqual(observed['centroid_row_sum_delta'].tolist(), [0, 23, -23])
        self.assertEqual(observed['centroid_col_sum_delta'].tolist(), [0, 23, -23])
        self.assertEqual(observed['flags'].tolist(), [1, 31, 31])
        changed = first.copy()
        changed[1] = 11
        with self.assertRaisesRegex(Exception, 'same-set'):
            support.pair_features(orders, changed, tokens, texts, full,
                                  left=np.array([1]), right=np.array([0]))


class SignedInputTests(unittest.TestCase):
    def test_smoke_reuse_requires_same_accepted_row_and_matrix(self):
        a, b = sample('a', 'dev'), sample('b', 'dev')
        smoke = support.SignedPhase(Path('/unused'), [a], np.array([[1.]]), {'a': {'sha': 'r'}}, {})
        dev = support.SignedPhase(Path('/unused'), [b, a], np.array([[0.], [1.]]),
                                  {'b': {'sha': 's'}, 'a': {'sha': 'r'}}, {})
        support.validate_smoke(smoke, dev)
        dev.index['a']['sha'] = 'changed'
        with self.assertRaisesRegex(Exception, 'dev smoke reuse'):
            support.validate_smoke(smoke, dev)
        dev.index['a']['sha'] = 'r'
        dev.scores[-1, 0] = 2
        with self.assertRaisesRegex(Exception, 'dev smoke score'):
            support.validate_smoke(smoke, dev)

    def test_paired_anchors_and_original_ap_readout_are_bound(self):
        order = np.arange(support.BUDGET)
        controls = {arm: reply(order) for arm in (*support.ANCHORS, support.AP)}
        diagnostics = {D1: dict(d_fallback=0, small_residual_fallback_cells=0)}
        expected = dict(mapping='m', bank='b', library='l', held=None, normal=None, bindings={'e006': 'x'},
                        d1=dict(rank_scale_fallback_steps=0, small_residual_fallback_cells=0),
                        anchor_diagnostics={}, controls=controls, original_values=np.zeros(len(support.ALL)))
        fresh = {arm: reply(order) for arm in support.plan.arms()}
        query = sample('one')
        row = dict({k: query[k] for k in ('source', 'category', 'split', 'id', 'group_id')},
                   image=query['sha256'], phase='test', run='run', experiment='stamp',
                   **{k: expected[k] for k in ('mapping', 'bank', 'library', 'held', 'normal', 'bindings')},
                   diagnostics=diagnostics, outputs=fresh, forward_order=list(fresh),
                   witnesses=witness_evidence({a: order for a in support.ANCHORS}, diagnostics, expected))
        values = np.r_[expected['original_values'], [o['s'] for o in fresh.values()]]
        with tempfile.TemporaryDirectory(dir='/tmp') as scratch:
            folder = Path(scratch) / 'run'
            receipt = dict(path=str(folder / 'jobs' / 'a.json.gz'))
            with patch.object(support.plan, 'read', return_value=receipt), patch.object(support, 'read_row', return_value=row):
                actual = support.selected_replies(receipt, folder, query, 'test', None, 'stamp', expected, values)
                self.assertEqual(actual, [fresh.get(arm, controls.get(arm)) for arm in support.ARMS])
                wrong = copy.deepcopy(row['witnesses'])
                wrong[D1]['output_sha256'] = 'misbound'
                row['witnesses'] = wrong
                with self.assertRaisesRegex(Exception, 'anchor witnesses'):
                    support.selected_replies(receipt, folder, query, 'test', None, 'stamp', expected, values)


class StatisticsTests(unittest.TestCase):
    def test_calibration_alignment_is_product_specific_and_strict(self):
        cal = [sample('a', 'cal'), sample('b', 'cal'), sample('c', 'cal', product='other')]
        test = [sample('d'), sample('e', gold=1), sample('f', product='other')]
        support.bind_cal_test('KSDD2', cal, test)
        wrong = [dict(test[0], pixel_sha=cal[0]['pixel_sha']), *test[1:]]
        with self.assertRaisesRegex(Exception, 'leakage in pixel_sha'):
            support.bind_cal_test('KSDD2', cal, wrong)
        cal_scores = arm_scores([1, 2, 9])
        test_scores = arm_scores([2, 3, 8])
        thresholds = {'surface': cal_scores[1], 'other': cal_scores[2]}
        features = support.operating_features(test, test_scores, cal, cal_scores, thresholds)
        self.assertEqual(features['alarm'][:, 0].tolist(), [False, True, False])
        self.assertEqual(features['twice_cal_midcdf_count'][:, 0].tolist(), [3, 4, 0])
        self.assertEqual(features['cal_product_count'].tolist(), [2, 2, 1])
        rows = list(support.cal_test_table('KSDD2', test, dict(scores=test_scores, **features),
                                           cal, cal_scores, thresholds))
        row = next(row for row in rows if row['product'] == 'surface' and row['arm'] == support.AP)
        self.assertEqual(row['test_normal_images'], 1)
        self.assertEqual(row['cal_images'], 2)
        self.assertEqual(row['test_normal_alarms'], 0)
        self.assertAlmostEqual(row['test_minus_cal_q95'], .05)

    def test_projected_cuts_join_all_fifteen_anchors_by_exact_name(self):
        cal_query = [sample('a', 'cal'), sample('b', 'cal')]
        new_arms = support.plan.columns('cal')
        old_arms = tuple(dict.fromkeys((*support.ALL, *support.ANCHORS)))
        new = np.vstack((np.arange(len(new_arms)) + 1., np.arange(len(new_arms)) + 2.))
        old = np.vstack((np.arange(len(old_arms)) + 1., np.arange(len(old_arms)) + 2.))
        cuts = SimpleNamespace(digest='current', cuts={'surface': dict(zip(new_arms, new[-1], strict=True))})
        inherited = SimpleNamespace(dataset='KSDD2', arm_ids=old_arms,
                                    cuts={'surface': dict(zip(old_arms, old[-1], strict=True))})
        signed = support.SignedPhase(Path('/unused'), cal_query, new, {}, {})
        with (patch.object(support, 'read_calibration', side_effect=[cuts, inherited]),
              patch.object(support, 'calibrate', return_value=cuts),
              patch.object(support, 'run_dir', return_value=Path('/old')),
              patch.object(support.plan, 'read', side_effect=[
                  {'calibration_sha256': cuts.digest}, {'spec': {'parents': {'f155': 'old'}}}]),
              patch.object(support.plan.f155_rows, 'load_scores', return_value=(cal_query, old))):
            projected, thresholds = support.projected_calibration('KSDD2', signed)
        for arm in support.ARMS:
            expected = old[:, old_arms.index(arm)] if arm in support.ANCHORS else new[:, new_arms.index(arm)]
            np.testing.assert_array_equal(projected[:, support.COLUMN[arm]], expected)
        np.testing.assert_array_equal(thresholds['surface'], projected[-1])

    def test_ranks_and_transitions_keep_both_directions(self):
        query = [sample('a'), sample('b', gold=1), sample('c'), sample('d', product='other')]
        scores = arm_scores([3, 1, 1, 100])
        scores[:, support.COLUMN[support.ZERO]] = [2, 4, 0, 100]
        ranks = support.twice_ranks(scores, query)
        self.assertEqual(ranks[:, support.COLUMN[support.AP]].tolist(), [2, 5, 5, 2])
        self.assertEqual(ranks[:, support.COLUMN[support.ZERO]].tolist(), [4, 2, 6, 2])
        n = len(query)
        effects = {name: np.zeros((n, len(support.PAIRS)), dtype=dtype)
                   for name, dtype in support.FEATURES.items()}
        effects['common'][:] = support.BUDGET
        answers = np.zeros(scores.shape, dtype=np.uint8)
        answers[:3, support.COLUMN[support.ZERO]] = [1, 2, 0]
        alarms = (scores > 2)
        data = dict(scores=scores, twice_product_score_rank=ranks, answer_class=answers, alarm=alarms, **effects)
        table = support.comparison_table('test', query, data)
        target = next(r for r in table if r['grouping'] == 'dataset' and r['stratum'] == 'all'
                      and (r['family'], r['left'], r['right']) == ('AP192', support.ZERO, support.AP))
        self.assertEqual([target['score_rank_up'], target['score_rank_down'], target['score_rank_same']], [1, 2, 1])
        self.assertEqual([target['alarm_gain'], target['alarm_loss'], target['alarm_both']], [1, 1, 1])
        self.assertEqual([target['other_to_no'], target['other_to_yes'], target['other_to_other']], [1, 1, 2])
        self.assertAlmostEqual(target['paired_score_delta_mean'], .25)
        row = next(r for r in support.score_table('test', query, data)
                   if r['grouping'] == 'product' and r['product'] == 'surface' and r['stratum'] == 'all'
                   and r['arm'] == support.AP)
        self.assertAlmostEqual(row['ap'], 1 / 3)
        self.assertAlmostEqual(row['auroc'], .25)


class ReceiptTests(unittest.TestCase):
    def test_exact_npz_csv_and_receipt_verification(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as scratch:
            root = Path(scratch)
            folder = root / 'new'
            tables = {'tiny': [{'rows': 2}]}
            arrays = {'value': np.array([1, 2], dtype='<i2')}
            receipt = {'type': 'synthetic'}
            with patch.object(common6, 'R', root):
                digest = support.save_stage(folder, tables, arrays, receipt)
                self.assertEqual(support.save_stage(folder, tables, arrays, receipt, verify=True), digest)
                with np.load(folder / 'images.npz', allow_pickle=False) as saved:
                    np.testing.assert_array_equal(saved['value'], arrays['value'])
                with self.assertRaisesRegex(Exception, 'byte mismatch'):
                    support.save_stage(folder, {'tiny': [{'rows': 3}]}, arrays, receipt, verify=True)


if __name__ == '__main__':
    unittest.main()
