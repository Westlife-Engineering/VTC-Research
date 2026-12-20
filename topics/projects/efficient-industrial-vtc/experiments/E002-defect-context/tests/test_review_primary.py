"""Prelock must reject partial designs and mismatched evidence before reading the review role."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from diagnostics import review as r


class PrimaryPrelockTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        here = Path(r.__file__).resolve().parent

        def ref(path):
            return dict(path=str(path), sha256=r._digest(path))

        refs = {k: dict(path=str(root/k), sha256='e'*64) for k in r.REQUIRED_ARTIFACTS}
        refs.update(criteria=ref(here.parent/'review_hypotheses.json'),
                    decision_program=ref(here/'primary_summary.py'))
        self.spec = dict(artifacts=refs, selectors=list(r.SELECTORS), data_lock=refs['design'],
                         hypotheses=json.loads(Path(refs['criteria']['path']).read_bytes()))
        self.proof = dict(cohort='d'*64, runs_sha256='c'*64)
        self.effects = dict(pairs=3)
        self.cols = [dict(selector=h, k=k) for h in ('visionselector', 's0') for k in (192, 72)]
        tables = {}
        for suffix, column, value in (('', '', ''), ('-classes', 'category,', 'A,')):
            f = root / ('primary' + suffix + '-01.csv')
            f.write_text('selector,k,' + column + 'comparable\n' + ''.join(
                f"{a['selector']},{a['k']},{value}{i}\n" for i, a in enumerate(self.cols)), encoding='utf-8')
            tables[f.name] = dict(sha256=r._digest(f), bytes=f.stat().st_size)
        self.panel = dict(schema='e002-primary-audit-v1', split='design', scope='all',
                          pairs=3, frozen_pairs=3, cohort_sha256=self.proof['cohort'], sources=['e'*64]*2,
                          script_sha256=refs['decision_program']['sha256'], exhibit_sha256=r._digest(here/'exhibit.py'),
                          columns=[dict(a, direction='no-interval') for a in self.cols],
                          four_directions=['no-interval']*4, tables=tables)
        self.planning = dict(schema='e002-primary-planning-v1', role='design', scope='all', objects=3,
                             primary='D-remove-location', metric='location/strict-correct', direction=-1,
                             assumed_true_effect=-.05, reference=.8, formal_acceptance_size='insufficient-evidence',
                             cohort=self.proof['cohort'], power_sha256='e'*64, effects_runs='c'*64,
                             inner=2000, outer=256, seed=421024, classes={'A': 3},
                             code={k:r._digest(here/k) for k in
                                   ('power.py', 'power_stats.py', 'power_primary.py', 'receipts.py')},
                             columns=[dict(a, comparable=i, by_class={'A':i}) for i, a in enumerate(self.cols)],
                             projections=[dict(allocation='observed-allocation', objects=3)])
        self.root = root
        self.ref = ref
        self.record()

    def record(self):
        for key, data in (('primary_summary', self.panel), ('joint_planning', self.planning)):
            path = self.root/(key+'.json')
            path.write_bytes(r._canonical(data))
            self.spec['artifacts'][key] = self.ref(path)

    def check(self):
        spec = r._spec(self.spec, self.root)
        r._check_primary(spec, self.proof, self.effects)

    def test_matches_or_rejects_missing_criteria(self):
        self.check()
        self.spec['artifacts'].pop('joint_planning')
        with self.assertRaisesRegex(ValueError, 'joint evidence'):
            self.check()

    def test_hypotheses_content_bound(self):
        self.spec['hypotheses'][0]['direction'] = 'unregistered'
        with self.assertRaisesRegex(ValueError, 'Criteria'):
            self.check()

    def test_prevent_pilot_substitution_and_misaligned_origins(self):
        for target, key, wrong in ((self.panel, 'scope', 'quick'), (self.panel, 'sources', ['d'*64]*2),
                                   (self.planning, 'scope', 'quick'), (self.planning, 'power_sha256', 'f'*64),
                                   (self.planning, 'effects_runs', 'a'*64), (self.planning, 'assumed_true_effect', -.10)):
            with self.subTest(key=key, wrong=wrong):
                prior = target[key]
                target[key] = wrong
                self.record()
                with self.assertRaisesRegex(ValueError, 'Primary panel|Joint planning'):
                    self.check()
                target[key] = prior

    def test_check_eligibility_and_table_digest(self):
        self.planning['columns'][1]['by_class']['A'] = 2
        self.record()
        with self.assertRaisesRegex(ValueError, 'eligible objects'):
            self.check()
        (self.root/'primary-classes-01.csv').write_text('tampered', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'table changed'):
            self.check()
