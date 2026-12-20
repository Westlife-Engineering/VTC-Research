"""Prelock must bind the actual design-only planning outputs."""
from pathlib import Path
import tempfile
import unittest

from diagnostics import matchcheck, power, power_export, review


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(review._canonical(value))
    return dict(path=str(path), sha256=review._digest(path))


class TestReviewPlanning(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.proof = dict(selectors=['uniform'], cohort='a'*64, runs_sha256='1'*64, analysis='effects')
        self.stats = dict(pairs=4, frozen_pairs=4, views=8, questions=24, threshold=-1.,
                          band=0., cohort_sha256=self.proof['cohort'])
        self.refs = {}
        code = review._protocol()['code_sha256']
        for name in ('matchcheck', 'power'):
            d = self.root/name
            if name == 'power':
                meta = dict(**power_export.PLAN, schema=power.SCHEMA, scope='development-design',
                            studies=12, formal_acceptance_size='insufficient-evidence', complete_design=True)
                files = ['POWER.md', 'scenarios.json']
            else:
                meta = dict(schema=matchcheck.SCHEMA, selectors=['uniform'])
                files = ['common-effects.jsonl', 'coverage.jsonl', 'effects.jsonl', 'imbalance.jsonl']
            stored = {}
            for f in files:
                ref = put(d/f, {'test': f})
                stored[f] = dict(bytes=(d/f).stat().st_size, sha256=ref['sha256'])
            stats = self.stats | meta | dict(files=stored, analysis_code_sha256={'effects.py': code['effects.py']})
            summary = put(d/'summary.json', stats)
            receipt = dict(self.proof, analysis=name, effects=None, summary_sha256=summary['sha256'])
            self.refs[name] = put(d/'evidence.json', receipt)
        report = put(self.root/'planning.csv', {'test': 1})
        self.refs['timing_source'] = put(self.root/'source.json', {'source': 1})
        self.refs['timing_power'] = put(self.root/'summary.json', dict(
            schema='vtc-real-timing-planning-v1', provenance='estimate', source=self.refs['timing_source']['sha256'],
            design_sha256=self.proof['cohort'], algorithm=code['E001/real_eval/latency_power.py'],
            pilot_objects=48, classes=24, outer=256, inner=2000, seed=421025, rows=448,
            file_sha256=report['sha256'], formal_size='undetermined'))

    def verify(self):
        review._check_planning(self.refs, self.proof, self.stats)

    def test_same_design_and_tamper(self):
        self.verify()
        (self.root/'power/scenarios.json').write_text('changed')
        with self.assertRaisesRegex(ValueError, 'Analysis output changed'):
            self.verify()

    def test_design_mismatch(self):
        self.proof.update(runs_sha256='2'*64)
        with self.assertRaisesRegex(ValueError, 'Unmatched development'):
            self.verify()

    def test_reject_different_wall_clock_source(self):
        self.refs['timing_source']['sha256'] = 'b'*64
        with self.assertRaisesRegex(ValueError, 'latency planning'):
            self.verify()
