"""Decision checks use only the published E001 controls and small synthetic tables."""
import unittest
from unittest.mock import patch

import decision_tables as dec


class DecisionTests(unittest.TestCase):
    def test_verify_programs(self):
        from diagnostics import review
        code = review._protocol()['code_sha256']
        dec.verify_programs(code)
        for name in ('decision_tables.py', 'panel_release.py', 'dose_summary.py', 'panel_figures.py'):
            with self.assertRaisesRegex(ValueError, 'Changed prelocked'):
                dec.verify_programs(code | {'E002/'+name: '1'*64})

    def test_disjoint_checks_match_receipts_and_roster(self):
        full = dict(dec.PINNED, split='design', pairs=4, frozen_pairs=4, pieces=8, views=8, questions=23,
                    cohort_sha256='a', runs_sha256='b', calibration_sha256='c')
        clean = dict(full, pairs=3, pieces=6, views=6, questions=17, disjoint=True, interventions=['d'])
        effects = {'effects.py':'y', 'effects_reads.py':'z', 'effects_stats.py':'w'}
        code = effects | {'receipts.py':'q'}
        sig = dict(calibration='c', runs_sha256='b', images=8, scope='all', wrapper='q')
        src = dict(clean, method='disjoint', evidence_sha256='d', analysis_code_sha256=effects)
        rows = {'deletion': dict(n='3', eligible='3')}
        self.assertIs(dec.omitted_pair(full, clean, rows, src, sig, code), rows)
        for changed in (dict(split='sealed-review'), dict(calibration_sha256='e'), dict(views=7),
                        dict(pieces=5), dict(frozen_pairs=3), dict(questions=22), dict(interventions=['x'])):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                dec.omitted_pair(full, clean | changed, rows, src | changed, sig, code)
        with self.assertRaisesRegex(ValueError, 'exceeds roster'):
            dec.omitted_pair(full, clean, {'deletion': dict(n='4', eligible='4')}, src, sig, code)
        with self.assertRaisesRegex(ValueError, 'Different disjoint'):
            dec.omitted_pair(full, clean, rows, src, sig | {'runs_sha256': 'x'}, code)
        for name in code:
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'Different disjoint'):
                dec.omitted_pair(full, clean, rows, src, sig, code | {name:'older'})

    @classmethod
    def setUpClass(cls):
        cls.proof, cls.rows = dec.load_design_controls()

    def test_frozen_design_controls(self):
        self.assertEqual(self.proof['cohort_sha256'][:8], '23aef232')
        exp = {'type': (11, 0, 104, 72, 12, 10, 1), 'location': (24, 0, 105, 50, 26, 18, 1)}
        for name, values in exp.items():
            m = dec.control_check(self.rows, name)
            self.assertEqual(tuple(m[k] for k in ('full', 'text', 'swap_target', 'swap_prior',
                                                  'to_visible', 'remapped_target', 'remapped_prior')), values)
            self.assertEqual(m['result'], 'signals')

    def test_sparse_or_one_sided_swap(self):
        selected = [r for r in self.rows if r['variant'] != 'reordered-options']
        self.assertEqual(dec.control_check(selected, 'location')['result'], 'missing')
        edited = [dict(r, after=(r['after'] - 12 if r['slice'] in ('normal', 'all') else r['after']))
                  if r['variant'] == 'swapped-image' and r['kind'] == 'type' else r for r in self.rows]
        self.assertEqual(dec.control_check(edited, 'type')['result'], 'insufficient')
        edited = [dict(r, hi_pp=0.) if r['variant'] == 'text-only' else r for r in self.rows]
        self.assertEqual(dec.control_check(edited, 'type')['result'], 'insufficient')

    def test_review_control_fields(self):
        x = dict(variant='reordered-options', slice='visible', kind='type', rule='generated', n=5, expected=5,
                 before=3, after=4, both_right=2, wrong_to_right=2, right_to_wrong=1, both_wrong=0,
                 control_follows_original=1, control_follows_original_given_correct=1/3,
                 control_invalid=0, original_invalid=1)
        self.assertEqual(dec.normalize(x, True)['original_target_given_correct'], 1)
        with self.assertRaisesRegex(ValueError, 'Conditional rate'):
            dec.normalize(dict(x, control_follows_original_given_correct=.1), True)
        with self.assertRaisesRegex(ValueError, 'Missing Full controls'):
            dec.normalize(dict(x, expected=8), True)

    def test_same_scope_required(self):
        common = dict(selector='s0', k='72', kind='type', family='background-fixed-remove-and-reverse',
                      scope='{"fixed":4}', phase='first', n='12', all_support='6', any_oppose='0',
                      family_result='supports', direction='supports')
        a = dict(common, operation='background-remove', sign='1')
        b = dict(common, operation='background-reverse', sign='-1')
        x = dec.background([a, b, dict(b, scope='')])
        self.assertEqual(len(x), 1)
        self.assertEqual(next(iter(x.values()))['status'], 'supports')
        with self.assertRaisesRegex(ValueError, 'Incomplete background'):
            dec.background([a, dict(b, scope='{"fixed":3}')])
        with self.assertRaisesRegex(ValueError, 'Non-paired'):
            dec.background([a, dict(b, n='11')])

    def test_sensitivities_and_missing_direction(self):
        self.assertTrue(dec.changes_direction('-0.1', '.01'))
        self.assertFalse(dec.changes_direction('0', '.01'))
        self.assertIsNone(dec.changes_direction('0', ''))
        self.assertEqual(dec.repeat('supports', 'supports'), 'supports')
        self.assertEqual(dec.repeat('supports', 'opposes'), 'not-established')
        self.assertEqual(dec.repeat('supports', None), 'missing')
        self.assertEqual(dec.repeat('degenerate', 'degenerate'), 'not-established')

    def test_no_pilot_as_review_batch(self):
        with patch.object(dec, 'pinned', return_value=dict(schema='e002-primary-audit-v1', scope='quick',
                             script_sha256=dec.sha(dec.BASE/'diagnostics/primary_summary.py'), tables={})):
            with self.assertRaisesRegex(ValueError, 'pilot'):
                dec.verified(('pilot', None), True)
