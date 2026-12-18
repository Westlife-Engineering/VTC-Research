"""CPU synthetic checks for P19 signed rows, selection and paired readouts."""

import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from extension.spatial_coverage import wc_mechanism as measures, wc_plan, wc_routes
from extension.spatial_coverage.wc_session import pack_gram
from analysis6 import tabulate
from common6 import digest
from contract6 import packet
from site_session import same_set_evidence
from extension.spatial_coverage.test_wc_runner import reply


def fixture(*, holdout=False, flip=False):
    ap = np.arange(575, -1, -1, dtype=np.float32)
    signal = np.zeros(576, dtype=np.float64)
    if not holdout:
        signal[190:196] = np.arange(1, 7)
    _, _, signal_order, ap_order, fallback = wc_routes.features(ap, signal)
    baseline = tuple(ap_order[:192])
    plus_one = tuple(range(1, 193))
    plain_set = tuple(range(4, 196))
    ap_out = reply(baseline, .5)
    other = reply(plus_one, .75 if not flip else .25)
    other.update(raw='different text', generated_ids=[13, 14], first_id=13, nt=2)
    plain = reply(plain_set, .125)
    outputs = {arm: dict(ap_out) for arm in wc_routes.ARMS}
    outputs['WC01'] = dict(ap_out, selection_order=list(reversed(ap_out['selection_order'])))
    outputs['WC05'] = other
    outputs['WC06'] = plain
    if flip:
        outputs['WC01'] = other
    diagnostics = {}
    for arm, out in outputs.items():
        order = out['selection_order']
        diagnostics[arm] = dict(signal_fallback=fallback, fallback=arm == 'WC05', zero_steps=1,
                                zero_gain=2, positive_C=3, clamped=4, dominant=6,
                                coverage=.5, min_coverage=.25, gain_sum=288., anomaly_sum=1.,
                                anomaly_contribution=.1, penalty=.2, candidates=200,
                                weighted=[.2, .3, .5], gain_steps=[.1, .2, .3, .4],
                                top6=[len(set(order[:n]).intersection(signal_order[:6])) for n in (32, 64, 192)],
                                top96=len(set(order).intersection(signal_order[:96])),
                                ap_selected=len(set(order).intersection(baseline)))
    aliases = same_set_evidence({'AP192': ap_out, 'FL_plain': plain}, outputs)
    plain_evidence = dict(selection_order_sha256=digest(plain['selection_order']),
                          archived_output_sha256=digest(plain), same_inputs=['WC06'])
    row = dict(outputs=outputs, diagnostics=diagnostics, forward_order=list(outputs),
               same_sets=aliases, p5_plain=plain_evidence)
    sample = dict(source='KSDD2', category='surface', split='dev' if holdout else 'test',
                  id='synthetic-normal' if holdout else 'synthetic-test', sha256='sha', group_id='group',
                  gold=int(not holdout), micro=not holdout, target=([0, 192], [.25, .75]))
    controls = measures.ParentImage(ap, signal, ap_out, plain)
    scores = np.asarray([out['s'] for out in outputs.values()])
    cuts = None if holdout else np.asarray([.5 if a != 'WC01' else .375 for a in measures.ENDPOINTS])
    return row, sample, controls, scores, cuts


def by_key(rows, phase, category, stratum, arm, reference=None, scope=None):
    keys = dict(phase=phase, category=category, stratum=stratum, arm=arm)
    if reference is not None:
        keys['reference'] = reference
    if scope is not None:
        keys['selection_scope'] = scope
    match = [r for r in rows if all(r[name] == value for name, value in keys.items())]
    if len(match) != 1:
        raise AssertionError((keys, len(match)))
    return match[0]


class MeasuresTest(unittest.TestCase):
    def test_placement_and_answer_semantics(self):
        empirical = measures._observe(*fixture())
        a = measures.ARMS.index('WC01')
        b = measures.ARMS.index('WC05')
        c = measures.ARMS.index('WC06')
        ap = measures.REFERENCES.index('AP192')
        p5 = measures.REFERENCES.index('FL_plain')
        self.assertTrue(empirical.same[a, ap])
        self.assertFalse(empirical.selection['same_order_images'][a, ap])
        self.assertEqual(empirical.selection['replaced_rows_mean'][b, ap], 1)
        self.assertEqual(empirical.selection['micro_coverage_mean'][b, ap], .75)
        self.assertEqual(empirical.selection['micro_coverage_delta_mean'][b, ap], .5)
        self.assertEqual(empirical.selection['top6_192_mean'][b, ap], 3)
        self.assertTrue(empirical.same[c, p5])
        self.assertFalse(empirical.response['token_sequence_changed_images'][a, ap])
        self.assertTrue(empirical.response['alarm_on_images'][a, ap])
        self.assertEqual(empirical.response['score_delta_mean'][a, ap], 0)
        self.assertTrue(empirical.response['text_changed_images'][b, ap])
        self.assertTrue(empirical.response['coverage_gain_alarm_on_images'][b, ap])
        self.assertTrue(empirical.diagnostics['clamped_images'][a])

    def test_rejects_score_reply_geometry_and_receipt_mutations(self):
        def score(row, expected):
            expected[0] += 1

        def identical_reply(row, expected):
            row['outputs']['WC01']['raw'] = 'changed'

        def diagnostics(row, expected):
            row['diagnostics']['WC01']['top96'] += 1

        def gains(row, expected):
            row['diagnostics']['WC01']['gain_sum'] += 1

        def aliases(row, expected):
            row['same_sets']['aliases']['WC01'].remove('AP192')

        def p5_binding(row, expected):
            row['p5_plain']['archived_output_sha256'] = 'changed'

        def reverse(row, expected):
            row['forward_order'].reverse()

        for change, message in ((score, 'signed scores'), (identical_reply, 'identical 192 rows'),
                                (diagnostics, 'diagnostic/geometry'), (gains, 'diagnostic/geometry'),
                                (aliases, 'same-set reference'), (p5_binding, 'P5 same-set'),
                                (reverse, 'endpoint order')):
            with self.subTest(change=change.__name__):
                row, sample, controls, expected, cuts = fixture()
                change(row, expected)
                with self.assertRaisesRegex(ValueError, message):
                    measures._observe(row, sample, controls, expected, cuts)

    def test_normal_fallback_and_score_deltas(self):
        observed = measures._observe(*fixture(holdout=True, flip=True))
        self.assertTrue(observed.diagnostics['signal_fallback_images'].all())
        self.assertNotIn('arm_alarms', observed.response)
        i = measures.ARMS.index('WC01')
        self.assertEqual(observed.response['score_delta_mean'][i, 0], -.25)
        total = measures.Totals()
        total.add(observed, None)
        self.assertEqual(total.normal_shift()[i, 0], -.25)

    def test_tables_preserve_paired_denominators_and_product_reference(self):
        norm = fixture(holdout=True, flip=True)
        micro = fixture()
        normal = fixture(flip=True)
        normal[1].update(gold=0, micro=False, id='normal-test')
        other = fixture()
        other[1].update(micro=False, id='other-test', category='different')
        second_norm = fixture(holdout=True)
        second_norm[1].update(category='different')

        class SyntheticPhase:
            def __init__(self, ds, phase, stamp):
                self.phase = phase
                self.sources = [dict(dataset=ds, source=phase, path='synthetic', sha256=stamp)]

            def observations(self):
                fixtures = (norm, second_norm) if self.phase == 'normal' else (micro, normal, other)
                for row, sample, controls, signed, thresholds in fixtures:
                    yield sample, measures._observe(row, sample, controls, signed, thresholds)

        with patch.object(measures, 'SignedPhase', SyntheticPhase), patch.object(wc_plan, 'check', return_value='stamp'):
            tables = measures.tables('KSDD2', 'stamp')
        self.assertEqual(set(tables), {'wc_diagnostics', 'wc_selection', 'wc_response', 'wc_mechanism_sources'})
        self.assertTrue(all(tabulate(rows).startswith(b'dataset,') for rows in tables.values()))
        sel = tables['wc_selection']
        res = tables['wc_response']
        rows = [by_key(res, 'test', 'surface', 'all', 'WC01', 'AP192', which)
                for which in ('all', 'same', 'different')]
        full, same, different = rows
        self.assertEqual([row['images'] for row in rows], [2, 1, 1])
        self.assertEqual([row['score_delta_mean'] for row in rows], [-.125, 0., -.25])
        self.assertEqual([row['normal_adjusted_delta_mean'] for row in rows], [.125, .25, 0.])
        self.assertEqual(full['alarm_on_images'], same['alarm_on_images'])
        self.assertEqual(different['alarm_on_images'], 0)
        self.assertEqual(by_key(res, 'test', 'ALL', 'all', 'WC01', 'AP192', 'all')['images'], 3)
        self.assertEqual(by_key(res, 'test', 'ALL', 'defect', 'WC01', 'AP192', 'all')['images'], 2)
        self.assertEqual(by_key(res, 'test', 'ALL', 'micro', 'WC01', 'AP192', 'all')['images'], 1)
        self.assertEqual(by_key(res, 'test', 'ALL', 'other', 'WC01', 'AP192', 'all')['images'], 1)
        self.assertEqual(by_key(res, 'test', 'ALL', 'normal', 'WC01', 'AP192', 'all')['images'], 1)
        self.assertIsNone(by_key(res, 'normal', 'surface', 'all', 'WC01', 'AP192', 'all')['arm_alarms'])
        self.assertEqual(by_key(sel, 'test', 'ALL', 'defect', 'WC05', 'AP192')['micro_coverage_mean'], .75)
        self.assertEqual(by_key(sel, 'test', 'surface', 'all', 'WC01', 'AP192')['same_set_images'], 1)
        self.assertIsNone(by_key(sel, 'test', 'surface', 'all', 'WC01', 'WC01')['first_different_step_mean'])
        self.assertEqual(len(tables['wc_mechanism_sources']), 2)

    def test_signed_parent_control_join(self):
        row, sample, controls, _, _ = fixture()
        mapping = {'input': 'same'}
        lineage = dict(bank='bank', library='library', mapping=mapping)
        sample_fields = {k: sample[k] for k in ('source', 'category', 'split', 'id', 'group_id')}
        image = dict(sample_fields, image=sample['sha256'])
        geometry = dict(ap=packet(controls.ap), signal=packet(controls.signal),
                        order=controls.ap_output['selection_order'], top6=2)
        phase = measures.SignedPhase.__new__(measures.SignedPhase)
        phase.ds, phase.phase, phase.base = 'KSDD2', 'test', 'base'
        phase.site_stamp, phase.p5_stamp = 'p17', 'p5'
        phase.site_folder, phase.p5_folder = Path('site'), Path('p5-run')
        key = sample['id']
        phase.site_index = {key: {'sha': 's'}}
        phase.p5_index = {key: {'sha': 'p'}}
        phase.ap_index = {key: {'sha': 'a'}}
        phase.ap_scores = np.asarray([.5])
        phase.plain_scores = np.asarray([.125])
        ap_raw = dict(image, **lineage, stamp='base', run='original',
                      outputs={'AP192': controls.ap_output}, signals={'ap192': geometry['ap']})
        site = dict(image, **lineage, run='site', phase='test', held=None, experiment='p17', normal=None,
                    baseline=geometry, ancestry={'e006': {'run': 'original', 'sha': 'a'}})
        p5 = dict(image, library='library', mapping=mapping, run='p5-run', phase='test', held=None,
                  experiment='p5', parent_row='a', parent_run='original', outputs={'FL_plain': controls.plain_output})
        row.update(**lineage, normal=None, bindings=dict(
            p17=dict(run='site', key=key, sha256='s'), p5=dict(run='p5-run', key=key, sha256='p'),
            ap_sha256=digest(geometry['ap']), signal_sha256=digest(geometry['signal']),
            ap_order_sha256=digest(geometry['order']), ap_top6=2))
        with patch.object(measures, 'read_row', side_effect=[site, p5, ap_raw]):
            joined = phase._controls(row, sample, None, key, 0)
        np.testing.assert_array_equal(joined.ap, controls.ap)
        self.assertEqual(joined.plain_output, controls.plain_output)
        with patch.object(measures, 'read_row', side_effect=[site, dict(p5, parent_row='wrong'), ap_raw]):
            with self.assertRaisesRegex(ValueError, 'signed source input'):
                phase._controls(row, sample, None, key, 0)
        phase.ap_scores[0] = 9.
        with patch.object(measures, 'read_row', side_effect=[site, p5, ap_raw]):
            with self.assertRaisesRegex(ValueError, 'signed score or order'):
                phase._controls(row, sample, None, key, 0)

    def test_production_row_is_hashed_on_the_single_read(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp).resolve()
            job = folder / 'jobs'
            job.mkdir()
            path = job / 'row.json.gz'
            blob = dict(id='sample', fingerprint='fp', value=7, gram=pack_gram(np.eye(576, dtype=np.float32)))
            raw = gzip.compress(json.dumps(blob).encode(), mtime=0)
            path.write_bytes(raw)
            rec = dict(path=str(path), id='sample', fingerprint='fp', nbytes=len(raw),
                       sha=hashlib.sha256(raw).hexdigest())
            original = Path.read_bytes
            reads = []

            def checked_read(path):
                reads.append(path)
                return original(path)

            with patch.object(Path, 'read_bytes', checked_read):
                self.assertEqual(measures._read_coverage_row(rec, folder),
                                 dict(id='sample', fingerprint='fp', value=7))
            self.assertEqual(reads, [path])
            with self.assertRaisesRegex(ValueError, 'digest'):
                measures._read_coverage_row(dict(rec, sha='wrong'), folder)
            with self.assertRaisesRegex(ValueError, 'key'):
                measures._read_coverage_row(dict(rec, id='wrong'), folder)
            with self.assertRaisesRegex(ValueError, 'location'):
                measures._read_coverage_row(rec, folder / 'other')


if __name__ == '__main__':
    unittest.main()
