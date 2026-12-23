"""Prelock must bind the actual design-only planning outputs."""
import csv
from hashlib import sha256
from itertools import product
from pathlib import Path
import tempfile
import unittest

from diagnostics import exhibit, matchcheck, power, power_export, review
from real_eval import latency_power, time_export


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(review._canonical(value))
    return dict(path=str(path), sha256=review._digest(path))


def timing_group(arm):
    pairs = []
    for shard, direction in sorted(time_export.slots('main')):
        prefix = f'/run/{arm}/{shard}/{direction}'
        row = dict(shard=shard, direction=direction, gpu=['gpu41', f'GPU-{shard}'])
        for role in ('full', 'candidate'):
            row[role] = f'{prefix}/{role}'
            row[role+'_exit_sha256'] = sha256(row[role].encode()).hexdigest()
        pairs.append(row)
    all_tasks = dict(requests=284, unique_questions=142, objects=48, categories=24, repeats=2000,
                     e2e=dict(p50_ratio=.89, p95_ratio=1.02))
    return dict(scope='main', edge=672, candidate=arm, projection='last', suite='wall', fixed=0,
                complete=True, missing=[], timing_schedules=[[[0, 0., 0]]], pairs=pairs,
                subsets={'both': {'all': all_tasks}})


def planning_rows():
    for arm, n, (scenario, target) in product(time_export.TARGETS, latency_power.PER_CLASS,
                                               latency_power.SCENARIOS):
        factor = 1. if target is None else target / .89
        probabilities = dict.fromkeys(review.TIMING_PROBABILITIES, .5)
        yield dict(arm=arm, scenario=scenario, per_class=n, objects=24*n, rescale=factor,
                   population_p50_ratio=.89*factor, population_p95_ratio=1.02*factor,
                   **probabilities, timing_ref80=False)


class TestReviewPlanning(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.proof = dict(selectors=['uniform'], cohort='a'*64, runs_sha256='1'*64, analysis='effects')
        self.stats = dict(pairs=4, frozen_pairs=4, views=8, questions=24, threshold=-1.,
                          band=0., cohort_sha256=self.proof['cohort'])
        self.refs = {}
        self.code = review._protocol()['code_sha256']
        for name in ('matchcheck', 'power'):
            d = self.root/name
            if name == 'power':
                meta = dict(**power_export.PLAN, schema=power.SCHEMA, scope='development-design',
                            studies=12, formal_acceptance_size='insufficient-evidence', complete_design=True)
                files = power_export.ANALYSIS_FILES
                code = {'power.py', 'power_stats.py'}
            else:
                meta = dict(schema=matchcheck.SCHEMA, selectors=['uniform'])
                files = exhibit.REQUIRED['matchcheck']
                code = {'matchcheck.py', 'geometry.py'}
            stored = {}
            for f in files:
                ref = put(d/f, {'test': f})
                stored[f] = dict(bytes=(d/f).stat().st_size, sha256=ref['sha256'])
            hashes = {key: self.code[key] for key in code | review.EFFECTS_CODE}
            stats = self.stats | meta | dict(files=stored, analysis_code_sha256=hashes)
            summary = put(d/'summary.json', stats)
            receipt = dict(self.proof, analysis=name, effects=None, summary_sha256=summary['sha256'])
            self.refs[name] = put(d/'evidence.json', receipt)
        self.timing = dict(schema=time_export.SCHEMA, provenance='local-measurement',
                           design_sha256=self.proof['cohort'], issues=[],
                           pair_groups=[timing_group(arm) for arm in time_export.TARGETS])
        self.rows = list(planning_rows())
        self.save_timing()

    def save_timing(self):
        path = self.root/'planning.csv'
        with path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)
        self.refs['timing_source'] = put(self.root/'source.json', self.timing)
        self.refs['timing_power'] = put(self.root/'summary.json', dict(
            schema='vtc-real-timing-planning-v1', provenance='estimate', source=self.refs['timing_source']['sha256'],
            design_sha256=self.proof['cohort'], algorithm=self.code['E001/real_eval/latency_power.py'],
            pilot_objects=48, classes=24, outer=256, inner=2000, seed=421025, rows=448,
            file_sha256=review._digest(path), formal_size='undetermined'))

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
        with self.assertRaisesRegex(ValueError, 'Frozen file changed'):
            self.verify()

    def test_reject_missing_pair_and_wrong_evidence_type(self):
        group = self.timing['pair_groups'][0]
        pair = group['pairs'].pop()
        self.save_timing()
        with self.assertRaisesRegex(ValueError, 'Incomplete or duplicate E001 timing pairs'):
            self.verify()
        group['pairs'].append(pair)
        self.timing['schema'] = 'fixture'
        self.save_timing()
        with self.assertRaisesRegex(ValueError, 'clean E001 timing summary'):
            self.verify()

    def test_reject_reused_receipt_and_ignore_optional_group(self):
        self.timing['pair_groups'].append(dict(scope='main', edge=672, projection='all', suite='wall', fixed=0))
        self.save_timing()
        self.verify()
        pairs = self.timing['pair_groups'][0]['pairs']
        pairs[0]['full_exit_sha256'] = pairs[1]['full_exit_sha256']
        self.save_timing()
        with self.assertRaisesRegex(ValueError, 'reused E001 timing receipt'):
            self.verify()

    def test_reject_duplicate_grid_and_inconsistent_population_ratio(self):
        row = self.rows.pop()
        self.rows.append(self.rows[0])
        self.save_timing()
        with self.assertRaisesRegex(ValueError, 'duplicate latency planning scenario'):
            self.verify()
        self.rows[-1] = dict(row, population_p95_ratio=.01)
        self.save_timing()
        with self.assertRaisesRegex(ValueError, 'disagrees with its E001 timing source'):
            self.verify()

    def test_reject_missing_effects_source_or_damaged_output(self):
        folder = self.root/'effects'
        files = {}
        for name in exhibit.REQUIRED['effects']:
            ref = put(folder/name, {'fixture': name})
            files[name] = dict(bytes=Path(ref['path']).stat().st_size, sha256=ref['sha256'])
        code = {key: self.code[key] for key in review.EFFECTS_CODE}
        summary = dict(files=files, analysis_code_sha256=code)
        path = folder/'evidence.json'
        review._check_analysis_outputs(path, summary, 'effects', exhibit.REQUIRED['effects'], review.EFFECTS_CODE)
        changed = dict(summary, analysis_code_sha256={})
        with self.assertRaisesRegex(ValueError, 'Analysis source changed or is incomplete'):
            review._check_analysis_outputs(path, changed, 'effects', exhibit.REQUIRED['effects'], review.EFFECTS_CODE)
        (folder/'effects.jsonl').write_text('altered')
        with self.assertRaisesRegex(ValueError, 'Analysis output changed'):
            review._check_analysis_outputs(path, summary, 'effects', exhibit.REQUIRED['effects'], review.EFFECTS_CODE)
