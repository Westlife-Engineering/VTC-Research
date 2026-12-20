from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image

from diagnostics import editplan, review
from diagnostics.panel import Panel


CATEGORIES = tuple(f'fixture-{i}' for i in range(24))


def _row(category, visibility, camera, item, *, pixels=1):
    group = f'{category}/{visibility}/{item}'
    view = f'{group}/{camera}.jpg'
    visible = visibility == 'visible'
    return {
        'role': 'confirmation', 'category': category, 'camera': camera, 'object_id': group,
        'group_id': group, 'view_id': view, 'image_member': view, 'visibility': visibility,
        'visibility_evidence': 'synthetic', 'object_defect_code': 'HS' if visible else 'OK',
        'official_view_code': 'HS' if visible else 'OK', 'defect_type': 'scratch' if visible else None,
        'mask_member': f'{group}/{camera}.png' if visible else None, 'mask_pixels': pixels if visible else None,
        'mask_mode': 'L' if visible else None, 'mask_sha256': None,
    }


def _raster(mode, color, kind):
    image = Image.new(mode, (1024, 1024), color)
    if kind == 'PNG':
        image.putpixel((6, 10), 100)
        image.putpixel((900, 800), 210)
    buffer = BytesIO()
    image.save(buffer, format=kind)
    return buffer.getvalue()


def _record(path, payload):
    path.write_bytes(payload)
    return {'path': str(path), 'sha256': sha256(payload).hexdigest()}


class ReviewTests(unittest.TestCase):
    def setUp(self):
        sandbox = TemporaryDirectory()
        self.addCleanup(sandbox.cleanup)
        self.root = Path(sandbox.name)
        data, release = self.root / 'data', self.root / 'archives'
        data.mkdir()
        release.mkdir()
        self.catalog = data / 'catalog.jsonl'
        self.spec = self.root / 'spec.json'
        self.prelock = self.root / 'prelock.json'
        self.output = self.root / 'sample'
        visible = _row(CATEGORIES[0], 'visible', 'C1', 1, pixels=2)
        normal = _row(CATEGORIES[0], 'normal', 'C1', 1)
        sibling = dict(visible, camera='C2', official_view_code='AK', filename_code='HS',
                       view_id=visible['view_id'].replace('C1', 'C2'),
                       image_member=visible['image_member'].replace('C1', 'C2'),
                       mask_member=visible['mask_member'].replace('C1', 'C2'))
        archive_path = release / 'synthetic.zip'
        with ZipFile(archive_path, 'w') as archive:
            for index, row in enumerate((visible, normal, sibling), 1):
                jpg = _raster('RGB', (index, index, index), 'JPEG')
                with Image.open(BytesIO(jpg)) as image:
                    rgb = sha256(b'1024x1024\n' + image.convert('RGB').tobytes()).hexdigest()
                row.update(archive_path=str(archive_path), source_sha256=sha256(jpg).hexdigest(), rgb_sha256=rgb)
                archive.writestr(row['image_member'], jpg)
                if row['mask_member']:
                    png = _raster('L', 0, 'PNG')
                    row['mask_sha256'] = sha256(png).hexdigest()
                    archive.writestr(row['mask_member'], png)
        self.catalog_payload = b''.join(review._canonical(row) for row in [
            {'role': 'design'}, visible, {'role': 'held-out'}, normal, {'role': 'calibration'}, sibling,
            {'role': 'train'}, {'role': 'bank'}, {'role': 'quarantine'},
        ])
        data_lock = _record(data / 'lock.json', review._canonical({
            'schema': 'realiad-s0-data-v1', 'seed': 42, 'dataset_revision': review.REVISION,
            'dataset_root': str(release), 'training_categories': list(CATEGORIES), 'held_out': ['fixture-held'],
            'files': {'catalog.jsonl': sha256(self.catalog_payload).hexdigest()},
        }))
        self.content = {
            'data_lock': data_lock,
            'artifacts': {name: _record(self.root / f'{name}.json', review._canonical({'fixture': name}))
                          for name in review.REQUIRED_ARTIFACTS},
            'selectors': ['uniform', 's0'],
            'hypotheses': [{'id': 'H1', 'contrast': 'add defect versus matched addition', 'direction': 'higher',
                            'subgroups': ['eligible-visible'], 'criterion': 'positive paired accuracy difference'}],
        }
        self.spec.write_bytes(review._canonical(self.content))
        guard = patch.object(review, '_design_ready')
        self.guard = guard.start()
        self.addCleanup(guard.stop)

    def _sample(self):
        expected = review.freeze_prelock(self.spec, self.prelock)
        self.catalog.write_bytes(self.catalog_payload)
        return expected, review.sample(self.prelock, expected, self.output)

    def test_roster_and_covered_sources(self):
        spec = self.content
        spec['artifacts'].pop('training')
        with self.assertRaisesRegex(ValueError, 'training'):
            review._spec(spec, self.root)
        spec['selectors'] = ['uniform']
        self.assertEqual(review._spec(spec, self.root), spec)
        files = review._protocol()['code_sha256']
        for source in ('analysis.py', 'matchcheck.py', 'power.py', 'selection_audit.py', 'E001/ivt/estimates.py',
                       'E002/decision_tables.py', 'E002/panel_release.py', 'E002/dose_summary.py',
                       'E002/panel_figures.py'):
            self.assertEqual(len(files[source]), 64)

    def test_evidence_gate_precedes_catalog_and_checks_full_analysis(self):
        expected = review.freeze_prelock(self.spec, self.prelock)
        self.guard.side_effect = ValueError('incomplete development evidence')
        with patch.object(review, '_confirmation_views') as opened:
            with self.assertRaisesRegex(ValueError, 'incomplete development'):
                review.sample(self.prelock, expected, self.output)
            opened.assert_not_called()
        design = dict(design_pairs=1, question_counts={'binary': 2})
        cal = dict(threshold=-0.5, noise_band=0.)
        winner = {'head': 'pointwise', 'final_sha256': 'b'*64}
        proof = dict(cohort='c'*64, selectors=['uniform', 's0'], images=2,
                     jobs=[dict(s0=winner, images=2, run_id='abc', counts={'questions': 2})],
                     comparisons={k:{'n':2} for k in ('full', 'uniform-3', 'uniform-8')})
        stats = dict(schema='e002-effects-v1', split='design', divisors=[3, 8], pairs=1,
                     frozen_pairs=1, views=2, pieces=2, questions=2, analysis_code_sha256={},
                     threshold=-.5, band=0., selectors=proof['selectors'], cohort_sha256=proof['cohort'])
        review._check_selection(design, cal, stats, proof, winner)
        with self.assertRaisesRegex(ValueError, 'unmatched'):
            review._check_selection(design, cal, stats, proof, None)
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            review._check_selection(design, cal, dict(stats, pairs=0), proof, winner)

    def test_sampler_fails_closed_before_catalog_on_missing_hypotheses_or_evidence(self):
        broken = self.content | {'hypotheses': [self.content['hypotheses'][0] | {'subgroups': []}]}
        self.spec.write_bytes(review._canonical(broken))
        with self.assertRaisesRegex(ValueError, 'subgroups'):
            review.freeze_prelock(self.spec, self.prelock)
        self.assertFalse(self.prelock.exists())
        self.spec.write_bytes(review._canonical(self.content))
        expected = review.freeze_prelock(self.spec, self.prelock)
        self.assertFalse(self.catalog.exists())
        with patch.object(review, '_confirmation_views') as opened:
            with self.assertRaisesRegex(ValueError, 'Frozen file changed'):
                review.sample(self.prelock, '0' * 64, self.output)
            Path(self.content['artifacts']['selection']['path']).write_text('changed', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'Frozen evidence artifact changed'):
                review.sample(self.prelock, expected, self.output)
            opened.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_tampered_catalog_does_not_publish(self):
        expected = review.freeze_prelock(self.spec, self.prelock)
        self.catalog.write_bytes(self.catalog_payload + review._canonical({'role': 'held-out'}))
        with self.assertRaisesRegex(ValueError, 'Catalog failed'):
            review.sample(self.prelock, expected, self.output)
        self.assertFalse(self.output.exists())

    def test_matches_maximum_size_and_tracks_scoped_shortfalls(self):
        rows = []
        for category in CATEGORIES:
            for j, camera in enumerate(sorted(review.CAMERAS)):
                rows.extend((_row(category, 'visible', camera, j, pixels=4000 if j % 2 else 1),
                             _row(category, 'normal', camera, j)))
        pairs, details = review._select({r['view_id']: r for r in rows}, CATEGORIES)
        self.assertEqual(len(pairs), 96)
        self.assertEqual(len({row['group_id'] for pair in pairs for row in pair}), 192)
        self.assertTrue(all((v['category'], v['camera']) == (n['category'], n['camera']) for v, n in pairs))
        for category, detail in details.items():
            self.assertEqual(detail['pair_target'], 4)
            self.assertEqual(detail['shortfall'], 0)
            self.assertEqual(len(detail['camera_counts']), 4, category)
            self.assertEqual(detail['visible_area_counts'], {'tiny': 2, 'larger': 2}, category)
        other, other_details = review._select({r['view_id']: r for r in reversed(rows)}, CATEGORIES)
        self.assertEqual((pairs, details), (other, other_details))

    def test_real_entrypoint_schemas_and_locked_pair_provenance(self):
        expected, result = self._sample()
        self.assertEqual(result | {'summary_sha256': None}, {
            'summary_sha256': None, 'review_pairs': 1, 'visible_images': 1, 'normal_images': 1,
            'pair_shortfall': 95,
        })
        self.assertEqual((self.output / 'prelock.json').read_bytes(), self.prelock.read_bytes())
        panel = Panel(self.output, result['summary_sha256'])
        self.assertTrue(panel.sealed)
        self.assertEqual(panel.lock['prelock_sha256'], expected)
        self.assertEqual(panel.lock['question_gaps'], {
            'location:no-unique-quadrant-with-60-percent': 1, 'type:unresolved-defect-code': 1,
        })
        self.assertEqual(set(panel.lock['per_category']), set(CATEGORIES))
        self.assertEqual(panel.lock['per_category'][CATEGORIES[0]]['shortfall'], 3)
        self.assertEqual(panel.lock['per_category'][CATEGORIES[1]]['shortfall'], 4)
        self.assertEqual(panel.selected('all', 0, 1), list(panel.roster))
        with self.assertRaises(AssertionError):
            panel.selected('quick', 0, 1)
        self.assertFalse(any(p.name.startswith(('quick', 'calibration')) for p in self.output.iterdir()))
        self.assertTrue(all(set(row) == {'question_id', 'kind', 'prompt', 'native_image'}
                            for row in panel.rows('model_requests')))
        visible = panel.images[panel.roster[0]]
        peer = panel.mate(visible['view_id'])
        self.assertEqual({visible['role'], peer['role']}, {review.REVIEW_ROLE})
        self.assertEqual(visible['source_role'], 'confirmation')
        self.assertEqual(panel.load(visible['view_id']).size, (1024, 1024))
        features = np.random.default_rng(17).standard_normal(editplan.FEATURE_SHAPE, dtype=np.float32)
        starts = {('uniform', d): tuple(range(editplan.GRID.n // d)) for d in editplan.DIVISORS}
        plan = editplan.build(self.output, visible, peer, features, starts, review_sha=panel.sha)
        self.assertEqual(plan['cohort_sha256'], panel.sha)
        self.assertEqual(plan['case']['split'], review.REVIEW_ROLE)
        with self.assertRaises(FileExistsError):
            review.sample(self.prelock, expected, self.output)
