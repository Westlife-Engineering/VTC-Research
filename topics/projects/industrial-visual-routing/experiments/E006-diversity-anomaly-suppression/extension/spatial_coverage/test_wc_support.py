"""Synthetic checks for the P19 development and normal support tables."""

from collections import defaultdict
from dataclasses import replace
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from common6 import sha
from extension.spatial_coverage import wc_support as support
from extension.spatial_coverage.test_wc_mechanism import fixture


def sample(key, gold=0):
    return dict(id=key, source=support.DS, category='surface', split='dev', gold=gold, micro=bool(gold))


class SupportTest(unittest.TestCase):
    def test_smoke_reuse_requires_same_receipt_scores_and_sample(self):
        smoke = support.SignedPhase(Path('smoke'), [sample('b')], np.array([[1., -0.]]),
                                   {'b': {'sha': 'b'}})
        dev = support.SignedPhase(Path('dev'), [sample('a'), sample('b'), sample('c', 1)],
                                 np.array([[0., 0.], [1., -0.], [0., 1.]]),
                                 {k: {'sha': k} for k in ('a', 'b', 'c')})
        with patch.dict(support.COUNTS, {'dev': (3, 2, 0)}):
            support.check_development_join(smoke, dev)
            with self.assertRaisesRegex(ValueError, 'values'):
                support.check_development_join(replace(smoke, scores=np.array([[1., 0.]])), dev)
            with self.assertRaisesRegex(ValueError, 'receipt'):
                support.check_development_join(replace(smoke, index={'b': {'sha': 'substitute'}}), dev)
            with self.assertRaisesRegex(ValueError, 'cohort'):
                support.check_development_join(replace(smoke, query=[sample('b', 1)]), dev)

    def test_inherited_values_are_compared_byte_for_byte(self):
        support.check_inherited_scores(np.asarray([1., -0.]), np.asarray([1., -0.]))
        with self.assertRaisesRegex(ValueError, 'bytes differ'):
            support.check_inherited_scores(np.asarray([1., -0.]), np.asarray([1., 0.]))

    def test_bound_receipt_and_development_geometry(self):
        row, image, controls, values, _ = fixture()
        image.update(split='dev')
        expected = dict(bank='bank', library='loo-input', mapping={'map': 'same'}, normal=None,
                        bindings={'p17': 'old'}, ap=controls.ap, signal=controls.signal,
                        controls={'AP192': controls.ap_output}, plain=controls.plain_output)
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / 'run'
            raw = folder / 'jobs' / 'attempt' / '0000.json.gz'
            raw.parent.mkdir(parents=True)
            row.update({k: expected[k] for k in ('bank', 'library', 'mapping', 'normal', 'bindings')})
            row.update({k: image[k] for k in ('id', 'split', 'source', 'category', 'group_id')})
            row.update(image=image['sha256'], phase='smoke', experiment='stamp', run=folder.name,
                       held=None, fingerprint='job',
                       gram={'format': support.plan.GRAM_FORMAT, 'sha256': 'gram', 'data': 'signed'})
            data = gzip.compress(json.dumps(row).encode())
            raw.write_bytes(data)
            receipt = dict(path=str(raw), id=row['id'], nbytes=len(data), sha=sha(data), fingerprint='job')
            observed = support.inspect_row(receipt, folder, image, 'smoke', None, 'stamp', expected, values)
            with self.assertRaisesRegex(ValueError, 'receipt identity'):
                support.inspect_row(receipt, folder, image, 'dev', None, 'stamp', expected, values)
            with self.assertRaisesRegex(ValueError, 'source input or holdout'):
                support.inspect_row(receipt, folder, image, 'smoke', None, 'stamp',
                                    dict(expected, normal={'excluded': 'image'}), values)
            with self.assertRaisesRegex(ValueError, 'digest'):
                support.inspect_row(dict(receipt, sha='bad'), folder, image, 'smoke', None, 'stamp',
                                    expected, values)
        groups = defaultdict(lambda: defaultdict(support.mechanism.Totals))
        support.add_observation(groups, 'dev', image, observed)
        tables = support.geometry_tables(groups)
        selected = next(r for r in tables['selection'] if r['arm'] == 'WC05'
                        and r['reference'] == 'AP192' and r['category'] == 'ALL' and r['stratum'] == 'micro')
        self.assertEqual(selected['phase'], 'dev')
        self.assertEqual(selected['images'], 1)
        self.assertEqual(selected['replaced_rows_mean'], 1.)
        answered = next(r for r in tables['response'] if r['arm'] == 'WC05' and r['reference'] == 'AP192'
                        and r['category'] == 'ALL' and r['stratum'] == 'micro' and r['selection_scope'] == 'different')
        self.assertEqual(answered['token_sequence_changed_images'], 1)
        self.assertNotIn('arm_alarms', answered)

    def test_development_ranking_handles_ties_and_respects_readout_scope(self):
        labels = np.array([False, True, False, True])
        matrix = np.zeros((len(labels), len(support.DEV_COLUMNS)))
        for arm in ('D', 'PatchCore224', 'WC02'):
            matrix[:, support.DEV_COLUMNS.index(arm)] = labels
        result = {row['arm']: row for row in support.development_rows(matrix, labels)}
        self.assertEqual(result['AP192']['ap'], .5)
        self.assertEqual(result['AP192']['auroc'], .5)
        self.assertEqual(result['WC02']['ap_difference'], .5)
        self.assertEqual(result['WC02']['auroc_difference'], .5)
        self.assertEqual(result['D']['visual_rows'], 576)
        self.assertEqual(result['D']['ap_difference'], '')
        self.assertEqual(result['PatchCore224']['score'], 'direct_visual')

    def test_normal_marginal_tail_and_paired_shift_are_distinct(self):
        matrix = np.zeros((2, len(support.NORMAL_COLUMNS)))
        matrix[:, support.NORMAL_COLUMNS.index('AP192')] = [0., 10.]
        matrix[:, support.NORMAL_COLUMNS.index('WC02')] = [10., 0.]
        result = {row['arm']: row for row in support.normal_rows(dict(category='fixture'), matrix)}
        row = result['WC02']
        self.assertEqual(row['images'], 2)
        self.assertEqual(row['q95_difference'], 0.)
        self.assertEqual(row['nearest_rank_q95_difference'], 0.)
        self.assertEqual(row['paired_delta_q95'], 9.)
        self.assertEqual(row['paired_delta_nearest_rank_q95'], 10.)
        self.assertEqual((row['positive'], row['negative'], row['unchanged']), (1, 1, 0))

    def test_matched_edges_and_factorial_orientation(self):
        pairs = {(axis, a, b): tuple(terms) for axis, a, b, terms in support.contrast_terms()}
        self.assertEqual(len([key for key in pairs if key[0] == 'grid_factorial']), 39)
        self.assertEqual(pairs['space_at_fixed_demand', 'WC06', 'WC09'], (('WC06', 1.), ('WC09', -1.)))
        self.assertEqual(pairs['space_at_four', 'WC53', 'WC58'], (('WC53', 1.), ('WC58', -1.)))
        self.assertTrue(all(abs(sum(w for _, w in terms)) < 1.e-14 for terms in pairs.values()))
        values = np.zeros((2, len(support.NORMAL_COLUMNS)))
        values[:, support.NORMAL_COLUMNS.index('WC06')] = [3., -1.]
        rows = support.contrast_rows(dict(phase='normal'), values, support.NORMAL_COLUMNS)
        wanted = next(r for r in rows if r['axis'] == 'space_at_fixed_demand' and r['arm'] == 'WC06')
        self.assertEqual(wanted['paired_delta_mean'], 1.)
        self.assertEqual((wanted['positive'], wanted['negative']), (1, 1))
        self.assertEqual(wanted['ap_difference'], '')

    def test_csv_verify_does_not_publish_or_replace(self):
        rows = [dict(arm='WC01', score=0.)]
        with tempfile.TemporaryDirectory() as temp, patch.object(support, 'OUT', Path(temp)):
            expected = support.output('development', rows, dry_run=True)
            path = Path(temp) / 'development.csv'
            self.assertFalse(path.exists())
            with self.assertRaises(FileNotFoundError):
                support.output('development', rows, verify=True)
            self.assertFalse(path.exists())
            self.assertEqual(expected, support.output('development', rows))
            self.assertEqual(expected, support.output('development', rows, verify=True))
            changed = path.read_bytes() + b'\n'
            path.write_bytes(changed)
            with self.assertRaisesRegex(ValueError, 'table changed'):
                support.output('development', rows, verify=True)
            self.assertEqual(path.read_bytes(), changed)


if __name__ == '__main__':
    unittest.main()
