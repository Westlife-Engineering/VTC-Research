"""Exercise the decision CSV and figure boundary with synthetic inputs only."""
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os
import unittest

from PIL import Image

import decision_tables as decisions
from diagnostics.primary_summary import interval_status
import paired_figures as paired


def fixture(root):
    def batch(name):
        measurements = (
            ((-.18, -.30, -.08), (-.07, None, None), (0, 0, 0), (-.02, -.08, .07),
             (-.10, -.24, -.01), (None, None, None))
            if name == 'design' else
            ((.15, .05, .25), (None, None, None), (-.07, -.10, .01), (-.12, -.22, -.04),
             (-.11, -.15, -.03), (.06, .06, .06))
        )
        roster = 120 if name == 'design' else 66
        primary, alarms = {}, {}
        for i, (key, (delta, lo, hi)) in enumerate(zip(paired.KEYS, measurements, strict=True)):
            n = roster - 2 * i - 15 if delta is not None else 0
            eligible = roster - 2 * i - 8
            primary[key] = dict(visible=roster, edit_eligible=eligible, no_target_question=eligible - n,
                                comparable=n, delta=delta, lo=lo, hi=hi, stable=n,
                                stable_delta=delta, tight_n=n - 1 if n else 0,
                                tight_delta=.04 if i == 0 and name == 'design' else delta,
                                direction=interval_status((lo, hi) if lo is not None else None, -1))
            normal = (
                (.03, .025, .05, 'above'),
                (0, 0, 0, 'undetermined'),
                (.01, -.01, .03, 'undetermined'),
                (-.02, -.04, .02, 'within'),
                (-.03, -.05, -.02, 'within'),
                (0, None, None, 'undetermined'),
            )
            j = (i + int(name == 'review')) % len(normal)
            for side in ('normal', 'visible'):
                value, low, high, state = normal[j]
                if side == 'visible':
                    value, low, high, state = .65, .55, .75, ''
                alarms[(*key, side)] = dict(selector=key[0], k=key[1], visibility=side, n=100,
                                           arms_strict_correct=[], arms_strict_valid=[], arms_tolerant_correct=[],
                                           arms_tau_alarm=[.15, .15 + value], new_yes_tau=0, removed_yes_tau=0,
                                           alarm_tau=value, alarm_tau_lo=low, alarm_tau_hi=high,
                                           alarm_check=state)
        return dict(primary=primary, qa={}, alarm=alarms, background={}, controls=[])

    table = decisions.Tables(root)
    verdict = decisions.decisions(table, batch('design'), batch('review'), {})
    table.finish()
    decisions.put(root / 'summary.json', dict(schema='e002-two-panels-v1', provenance='local-measurement',
                    primary_result=verdict, formal_acceptance='undetermined', criteria_sha256=decisions.CRITERIA,
                    script_sha256=decisions.sha(decisions.BASE / 'decision_tables.py'),
                    files=table.files, rows=table.rows))
    return decisions.sha(root / 'summary.json')


class PairedFigureTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / 'decision'
        self.digest = fixture(self.source)

    def test_complete_pairs_preserve_sign_intervals_and_role(self):
        release, deletion, alarms = paired.load((self.source, self.digest))
        self.assertEqual(release['primary_result'], 'not-established')
        self.assertEqual([len(v) for v in deletion.values()], [6, 6])
        self.assertEqual(paired.KEYS[4:], (('uniform', '192'), ('uniform', '72')))
        point, counts, status, sensitivity = deletion['design'][0]
        self.assertEqual((point.mean, point.low, point.high), (-18, -30, -8))
        self.assertEqual((counts, status, sensitivity), ('105/112/120', '支持预设方向', '反向 严 · 缺测 去重'))
        self.assertEqual(deletion['review'][0][1:3], ('51/58/66', '反向'))
        self.assertEqual(deletion['design'][1][0].interval, 'missing')
        self.assertEqual(deletion['design'][2][0].interval, 'degenerate')
        self.assertEqual(deletion['review'][1][:3],
                         (paired.Estimate(None, None, None, 'missing'), '0/56/66', '无可比题'))
        self.assertEqual(alarms['design'][0][0], paired.Estimate(3, 2.5, 5, 'observed'))
        self.assertEqual(alarms['design'][0][1:3], ('15 → 18 / 100', '超界'))
        self.assertEqual(alarms['review'][0][2:], ('未确定', '区间退化'))
        self.assertEqual(alarms['design'][3][2], '界内')

    def test_bad_summary_and_tampering_of_bound_files_fail(self):
        with self.assertRaisesRegex(ValueError, 'Unverified source'):
            paired.load((self.source, '0'*64))
        for filename in ['secondary-01.csv', 'deletion-01.csv', 'alarms-01.csv']:
            path = self.source / filename
            data = path.read_bytes()
            path.write_bytes(data + b'\n')
            with self.assertRaisesRegex(ValueError, 'Unverified source table'):
                paired.load((self.source, self.digest))
            path.write_bytes(data)

    def test_uniform_cannot_become_a_primary_cell(self):
        csv = self.source / 'deletion-01.csv'
        csv.write_bytes(csv.read_bytes().replace(b',control,', b',primary,', 1))
        manifest = self.source / 'summary.json'
        report = json.loads(manifest.read_bytes())
        report['files'][csv.name] = dict(bytes=csv.stat().st_size, sha256=decisions.sha(csv))
        manifest.unlink()
        decisions.put(manifest, report)
        with self.assertRaisesRegex(ValueError, 'Changed deletion roles'):
            paired.load((self.source, decisions.sha(manifest)))

    @unittest.skipUnless(os.environ.get('IVT_FONTS'), 'requires pinned E002 fonts')
    def test_png_render_records_evidence_and_does_not_overwrite(self):
        args = Namespace(decisions=(self.source, self.digest), fonts=Path(os.environ['IVT_FONTS']),
                         output=self.root / 'figures')
        paired.render(args)
        sources = json.loads((args.output / 'sources.json').read_bytes())
        self.assertEqual(sources['decisions_sha256'], self.digest)
        self.assertEqual(set(sources['input_files']), {'deletion-01.csv', 'alarms-01.csv'})
        self.assertEqual(set(sources['files']), {'paired-deletion.png', 'paired-normal-alarm.png'})
        for name, digest in sources['files'].items():
            self.assertEqual(digest, decisions.sha(args.output / name))
            with Image.open(args.output / name) as im:
                self.assertEqual(im.info['Decision summary SHA-256'], self.digest)
        with self.assertRaisesRegex(ValueError, 'New destination'):
            paired.render(args)


if __name__ == '__main__':
    unittest.main()
