"""Algebra, subgroup and evidence checks for the compact E002 release."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from diagnostics import exhibit as ex
from ivt.spec import stable, sha


def pair():
    row = dict(terms=[['ordinary', -1], ['target', 1]], kind='type')
    gain = 1/3
    reads = lambda x: dict(margin=x, reads={r: dict(correct=x, valid=1) for r in ex.RULES[:2]})
    counts = dict(wrong_to_right=gain, right_to_wrong=0, both_right=0, both_wrong=1-gain)
    stat = dict(n=1, pieces=1, arms={'ordinary': reads(0), 'target': reads(gain)},
                effects={k: dict(mean=gain) for k in ('margin', 'correct_strict', 'correct_tolerant')},
                transitions={r: counts.copy() for r in ex.RULES[:2]})
    return row, stat


class ExhibitTest(unittest.TestCase):
    def test_fractional_transitions(self):
        r, s = pair()
        ex.validate_effect(r, s)
        s['transitions']['strict']['right_to_wrong'] = .1
        with self.assertRaisesRegex(ValueError, 'Transition'):
            ex.validate_effect(r, s)

    def test_interaction_algebra(self):
        r, s = pair()
        r.update(terms=[['neither', 1], ['d', -1], ['c', -1], ['both', 1]])
        a, b = s['arms'].values()
        s['arms'] = dict(both=b, d=a, c=a, neither=a)
        del s['transitions']
        ex.validate_effect(r, s)
        r['terms'][1][1] = 1
        with self.assertRaisesRegex(ValueError, 'Arm order'):
            ex.validate_effect(r, s)

    def test_scope(self):
        s = dict(original_rows=192, treated_rows=192, swaps=3, doses=[['dose-0', 1], ['dose-3', 4]],
                 dose_m=3, dose_offset=1)
        r = dict(area='all', comparison='context-dose-near1', contrast_role='dose-endpoint',
                 subset='available', scope=s, divisor=3)
        self.assertTrue(ex.select(r))
        self.assertEqual(ex.scope_info(r)['offset'], 1)
        r['scope'] = None
        self.assertFalse(ex.select(r))
        with self.assertRaisesRegex(ValueError, 'exact length'):
            ex.scope_info(r)
        r.update(comparison='background-short-add')
        self.assertFalse(ex.select(r))

    def test_fail_closed(self):
        with tempfile.TemporaryDirectory() as name:
            p = Path(name)
            f = p/'evidence.json'
            f.write_text(stable(dict(analysis='effects', effects='x', summary_sha256='x')))
            (p/'summary.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'Wrong evidence'):
                ex.verify(p, 'wrong-sha', 'effects')
            with self.assertRaisesRegex(ValueError, 'Summary hash'):
                ex.verify(p, sha(f), 'effects')

    def test_csv_limits(self):
        with tempfile.TemporaryDirectory() as name, patch.object(ex, 'CHUNK_BYTES', 25):
            dest = Path(name)/'tables'
            t = ex.Tables(dest)
            try:
                t.add('t', dict(key='camera', n=1))
                t.add('t', dict(n=2, key='camera'))
                t.add('t', dict(n=3, key='camera'))
                with self.assertRaisesRegex(ValueError, 'Schema'):
                    t.add('t', dict(n=1))
            finally:
                t.finish()
            self.assertEqual(len(t.files), 2)
            for key, value in t.files.items():
                self.assertEqual(sha(dest/key), value['sha256'])
                self.assertLessEqual(value['bytes'], 25)
                self.assertTrue((dest/key).read_text().startswith('key,n\n'))
