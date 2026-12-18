"""Static P17 tests, plus an optional signed, development-only geometry replay."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

import site_plan as plan
import site_routes as routes
from common6 import ALL, cohort, digest, hashfile, keyset
from contract6 import packet
from site_accept import calibration, score_table, validate_payload
from site_fleet import ROOT, predecessor_release
from site_session import (AP192, Parents, baseline_checks, check_normal_gpu, normal_membership, query_geometry,
                          same_set_evidence)
from stage6 import read_index
from statistics6 import calibrate, read_calibration, write_calibration


def sample(i):
    return dict(id=f'i{i}', group_id=f'g{i}', sha256=f'bytes{i}', pixel_sha=f'pixels{i}',
                source='KSDD2', category='surface', split='dev', revision='rev')


def response(order):
    return dict(selected=sorted(order), selection_order=list(order), position_hash='a' * 64,
                yes=-1., no=-2., s=1., raw='yes', first_id=4, generated_ids=[4], nt=1,
                stop='eos', layer_lengths=[229] * 28, kv_shape=[1, 4, 229, 128],
                kv_bytes=28 * 2 * 4 * 229 * 128 * 2)


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ROOT.mkdir(exist_ok=True, parents=True)

    def test_partitions_exactly_cover_protocol(self):
        expected = {('smoke', 'KSDD2'): 16, ('dev', 'KSDD2'): 615, ('normal', 'all'): 876}
        for phase, ds in plan.PHASES:
            total = sum(stop - start for _, _, start, stop, _ in plan.partitions(phase, ds))
            self.assertEqual(total, expected.get((phase, ds), len(plan.identities(phase, ds))))
        smoke = {s['id'] for s, _ in plan.identities('smoke', 'KSDD2')}
        self.assertEqual(len(smoke), 16)
        self.assertEqual([j-i for _,_,i,j,_ in plan.partitions('smoke','KSDD2')], [2]*8)
        self.assertEqual(sum(plan.reverse_required(s, 'smoke', h) for s, h in plan.identities('smoke', 'KSDD2')), 2)
        self.assertEqual(sum(plan.reverse_required(s, 'normal', h) for s, h in plan.identities('normal', 'all')), 28)
        self.assertIn(plan.tag('cal', 'VisA'), plan.dependencies('test', 'VisA'))
        self.assertNotIn(plan.tag('cal', 'MVTec'), plan.dependencies('test', 'VisA'))
        self.assertIn(plan.P16, plan.dependencies('smoke', 'KSDD2'))

    def test_exclusion_is_by_complete_image_and_preserves_template_order(self):
        refs = [sample(i) for i in range(3)]
        for held in (0, 1, 2):
            got = normal_membership(refs[held], refs, held)
            self.assertEqual(got['membership'], keyset(refs[:held] + refs[held + 1:]))
            self.assertEqual(got['template'], refs[int(held == 0)]['id'])
            self.assertEqual(got['excluded']['block_rows'], [held * 2304, (held + 1) * 2304])
        for field in ('id', 'group_id', 'sha256', 'pixel_sha'):
            contaminated = [refs[0], dict(refs[1], **{field: refs[0][field]}), refs[2]]
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'remains in library'):
                normal_membership(contaminated[0], contaminated, 0)

    def test_patch_search_receives_only_the_reduced_bank(self):
        merger = torch.arange(3).repeat_interleave(576)[:, None]
        layers = {n: torch.arange(3).repeat_interleave(2304)[:, None] for n in (8, 16, 24)}
        bank = SimpleNamespace(merger=merger, layers=layers)
        a16 = np.linspace(0., 1., 576, dtype=np.float32)
        ref16 = np.ones(576, dtype=np.float32)
        ap = AP192(a16, ref16)
        for held in range(3):
            inp = SimpleNamespace(visual_tokens=merger[held * 576:(held + 1) * 576])
            blocks = {n: b[held * 2304:(held + 1) * 2304] for n, b in layers.items()}
            expected = dict(held=held, a16=a16, ref16=ref16, ap=ap, signal=ap.astype(np.float64),
                            order=routes.ap192_order(ap))
            with patch('site_session.features6.normalize', side_effect=lambda x: x), patch(
                    'site_session.features6.patch_scores', return_value=(torch.from_numpy(a16),
                                                                         torch.from_numpy(ref16))) as search:
                np.testing.assert_array_equal(check_normal_gpu(inp, blocks, bank, expected), ap)
                query, used = search.call_args.args
                self.assertIs(query, blocks[16])
                self.assertTrue(search.call_args.kwargs['need_template'])
                torch.testing.assert_close(used[:, 0], torch.tensor([i for i in range(3) if i != held])
                                           .repeat_interleave(2304), rtol=0, atol=0)
                self.assertEqual(int(used[0]), int(held == 0))
            with patch('site_session.features6.normalize', side_effect=lambda x: x), patch(
                    'site_session.features6.patch_scores', return_value=(torch.from_numpy(a16),
                                                                         torch.zeros(576))):
                with self.assertRaises(AssertionError):
                    check_normal_gpu(inp, blocks, bank, expected)

    def test_normal_parent_uses_held_plus_one_scale_and_bound_raw_ap(self):
        refs = [sample(i) for i in range(3)]
        held = 0
        selected = refs[held]
        membership = normal_membership(selected, refs, held)
        position = routes.ap192_order(np.ones(576, np.float32)).tolist()
        rows = dict(run='base', image=selected['sha256'], mapping={}, library='lib',
                    **{k: selected[k] for k in ('source', 'category', 'split', 'id', 'group_id')})
        maps = {f'a2_block{n}': packet(np.full(576, 1., np.float32)) for n in (8, 16, 24)}
        ref16 = packet(np.ones(576, np.float32))
        p1 = dict(rows, excluded=held, maps=maps, outputs={'AP192': response(position)},
                  membership=membership['membership'], template=membership['template'])
        p5 = dict(rows, held=held, parent_row='one', parent_run='base', outputs={})
        p16_geom = dict(maps={**maps, 'ref16': ref16}, native_maps={'ap192': digest(ref16)})
        p16 = dict(rows, held=held, bank='bank', missing={}, outputs={f'P16_{i}': {} for i in range(224)},
                   sources=dict(p1='one', p5='five'),
                   evidence=p16_geom, **membership)
        rec = [{'sha': a} for a in ('one', 'five', 'sixteen')]
        p16_index = dict(fresh=rec[2], p1=rec[0], p5=rec[1], image=selected['sha256'], held=held, missing={})
        sources = {plan.NORMAL: rec[0], plan.P5: rec[1], plan.P16: p16_index}
        by_sha = dict(zip(('one', 'five', 'sixteen'), (p1, p5, p16), strict=True))
        ref = np.ones((3, 4, 576), np.float32)
        scale = np.array([[[0., 1.]] * 3, [[.5, .25]] * 3, [[3., 1.]] * 3, [[4., 1.]] * 3])
        parents = Parents('base', None)
        parents.index = Mock(side_effect=lambda name: {plan.reference_key(selected, held): sources[name]})
        with patch('site_session.read_row', side_effect=lambda entry: by_sha[entry['sha']]), patch(
                'site_session.normal_geometry', return_value=(ref, scale, {'nested': 'scale'})), patch(
                'site_plan.products', return_value={('KSDD2', 'surface'): refs}):
            result = parents.normal(selected, held)
            np.testing.assert_array_equal(result['signal'], np.full(576, 2.))
            np.testing.assert_array_equal(result['ap'], np.ones(576, np.float32))
            self.assertEqual(result['ancestry']['geometry']['scale_row'], 1)
            p16_geom['native_maps']['ap192'] = 'changed'
            with self.assertRaisesRegex(ValueError, 'AP raw-score mismatch'):
                parents.normal(selected, held)

    def test_equal_sets_require_the_complete_readout(self):
        order = list(range(192))
        controls = {'AP192': response(order)}
        out = {'SITE_B': response(order[::-1]), 'SITE_A': response(order)}
        equal = same_set_evidence(controls, out)
        self.assertEqual(equal['aliases']['SITE_B'], ['AP192', 'SITE_A'])
        self.assertEqual(equal, same_set_evidence(controls, dict(sorted(out.items()))))
        different = out['SITE_B'].copy()
        different['raw'] = 'no'
        with self.assertRaisesRegex(ValueError, 'different readout'):
            same_set_evidence(controls, {'SITE_B': different})
        different['selected'] = list(range(1, 193))
        different['selection_order'] = different['selected'][:]
        self.assertEqual(same_set_evidence(controls, {'SITE_B': different})['distinct_inputs'], 2)

    def test_acceptance_checks_an_independent_selector_and_reverse_receipts(self):
        selected = sample(0)
        ap = np.arange(576, dtype=np.float32) * np.float32(.001)
        signal = -ap.astype(np.float64)
        order = routes.ap192_order(ap)
        outputs, diagnostic = routes.choose(ap, signal)
        values = {a: response(o.tolist()) for a, o in outputs.items()}
        expected = dict(mapping={}, bank='bank', library='lib', ap=ap, signal=signal, order=order,
                        normal=None, ancestry={'e006': 'ref'}, held=None, controls={}, baseline_top6=0)
        job = dict(phase='smoke', run='run', experiment='stamp', reference={'bank': 'lib'})
        row = dict(image=selected['sha256'], **{k: selected[k] for k in ('source', 'category', 'split', 'id', 'group_id')},
                   phase='smoke', run='run', experiment='stamp', fingerprint=digest(job),
                   mapping={}, bank='bank', library='lib', held=None, normal=None, ancestry=expected['ancestry'],
                   baseline=dict(ap=packet(ap), signal=packet(signal), order=order.tolist(), top6=0),
                   outputs=values, diagnostics=diagnostic, repeats={a: digest(v) for a, v in values.items()},
                   forward_order=list(routes.ARMS), reverse_order=list(reversed(routes.ARMS)),
                   same_sets=same_set_evidence({}, values), start=1., end=2.,
                   timings=dict(by_arm={a: 1. for a in values}, input=1., routing=1., readout=1., reverse=1.))
        with patch('site_plan.reverse_required', return_value=True):
            scores, n, _ = validate_payload(row, selected, None, job, expected)
            self.assertEqual((scores, n), ([1.] * 56, 56))
            with self.assertRaisesRegex(ValueError, 'wrong independent reverse'):
                validate_payload(dict(row, repeats={}), selected, None, job, expected)
            with self.assertRaisesRegex(ValueError, 'diagnostics or response order'):
                validate_payload(dict(row, diagnostics={}), selected, None, job, expected)

    def test_score_table_aligns_by_id_and_keeps_original_columns(self):
        old = np.arange(2 * len(ALL), dtype=np.float64).reshape(2, len(ALL))
        values = {'second': [2.] * 56, 'first': [1.] * 56}
        table = score_table(['first', 'second'], values, old)
        np.testing.assert_array_equal(table[:, :64], old)
        np.testing.assert_array_equal(table[:, 64:], np.tile([[1.], [2.]], (1, 56)))
        with self.assertRaisesRegex(ValueError, 'sample completeness'):
            score_table(['first', 'first'], values)
        self.assertEqual(score_table(['second', 'first'], values).shape, (2, 56))

    def test_first_stage_blocked_until_p16_signature(self):
        with patch('site_fleet.R') as root, patch('site_fleet.released') as drain:
            (root / 'control' / (plan.P16 + '-id')).is_file.return_value = False
            self.assertIsNone(predecessor_release())
            drain.assert_not_called()
        with patch('site_process.watcher'), patch('site_process.predecessor_release', return_value=None), patch(
                'site_plan.submit') as submit:
            from site_process import enqueue
            with self.assertRaisesRegex(ValueError, 'released workers required'):
                enqueue('smoke', 'KSDD2')
            submit.assert_not_called()

    def test_p16_gate_checks_receipt_and_drains_every_slot(self):
        with TemporaryDirectory(dir=ROOT) as work:
            tmp = Path(work)
            run = tmp / 'expanded'
            ctl = tmp / 'control'
            for path in (run, ctl, tmp / 'slots/g0-fixture'):
                path.mkdir(parents=True)
            (ctl / (plan.P16 + '-id')).touch()
            (ctl / 'stop').touch()
            hashes = {}
            for name in ('index', 'scores', 'jobs'):
                f = run / (name + ('.npy' if name == 'scores' else '.json'))
                f.write_text(name)
                hashes[name + '_sha256'] = hashfile(f)
            spec = {'rows': 'order'}
            seal = tmp / 'protocol.json'
            seal.write_text(json.dumps(dict(spec=spec, stamp=digest(spec))))
            (run / 'accepted.json').write_text(json.dumps(dict(
                experiment=digest(spec), run=run.name, phase='full', images=876, arm_count=225,
                order='order', **hashes)))
            old = SimpleNamespace(CONTROL=ctl, P=tmp / 'pending', ACTIVE=tmp / 'active',
                                  FAILED=tmp / 'failed', DONE=tmp / 'done', SLOTS=tmp / 'slots')
            with patch('site_fleet.R', tmp), patch('site_fleet.P16_LOCK', seal), patch(
                    'site_fleet.predecessor', old), patch('site_fleet.run_dir', return_value=run):
                self.assertIsNone(predecessor_release())
                (old.SLOTS / 'g0-fixture/end.json').write_text('{"rc": 0}')
                released = predecessor_release()
                self.assertEqual(released['accepted'], hashfile(run / 'accepted.json'))
                (run / 'scores.npy').write_text('changed')
                with self.assertRaisesRegex(ValueError, 'incomplete P16 full evidence'):
                    predecessor_release()

    def test_calibration_keeps_64_controls_and_binds_test_cutoff(self):
        ds = 'KSDD2'
        query = [dict(sample(i), split='cal', gold=0) for i in range(20)]
        original = np.tile(np.arange(20, dtype=np.float64)[:, None], (1, 64))
        fresh = np.tile(-np.arange(20, dtype=np.float64)[:, None], (1, 56))
        with TemporaryDirectory(dir=ROOT) as work:
            tmp = Path(work)
            base, folder = tmp / 'base', tmp / 'site'
            for path in (base, folder):
                path.mkdir()
            write_calibration(base / 'cuts.json', calibrate(ds, query, original, arm_ids=ALL))
            with patch('site_accept.run_dir', return_value=base):
                cut = calibration(folder, ds, query, np.column_stack((original, fresh)), verify=False)
            threshold = read_calibration(folder / 'cuts.json')
            self.assertEqual(cut['thresholds'], 120)
            self.assertEqual(threshold.cuts['surface']['AP192'], 18.)
            self.assertEqual(threshold.cuts['surface'][routes.ARMS[0]], -1.)
            receipt = dict(experiment='stamp', run=folder.name, phase='cal', dataset=ds,
                           arms=list(plan.SCORED), **cut)
            for name in ('index', 'scores', 'jobs'):
                path = folder / (name + ('.npy' if name == 'scores' else '.json'))
                path.write_text(name)
                receipt[name + '_sha256'] = hashfile(path)
            (folder / 'accepted.json').write_text(json.dumps(receipt))
            with patch('site_plan.dependencies', return_value=[plan.tag('cal', ds)]), patch(
                    'site_plan.run_dir', return_value=folder), patch('site_plan.cohort', return_value=(
                        {'surface': []}, query)):
                gate = plan.gates('test', ds, 'stamp')
                path = folder / 'cuts.json'
                self.assertEqual(gate[str(path)], cut['cuts_sha256'])
                path.chmod(0o600)
                with self.assertRaisesRegex(ValueError, 'sealed 120-column calibration'):
                    plan.gates('test', ds, 'stamp')


def verify_development_geometry():
    ids, q, ap, signal, orders, u53, _ = query_geometry('KSDD2', 'dev')
    assert len(q) == len(ids) == 631
    for i, (image, raw, field, order, support) in enumerate(zip(q, ap, signal, orders, u53, strict=True)):
        assert ids[image['id']] == i
        baseline_checks(raw, field, order, support)
    original = plan.original_stamp()
    pilot = read_index('smoke', original)
    dev = read_index('dev', original)
    assert len(pilot) == 16 and set(pilot) == {s['id'] for s in cohort('KSDD2', 'smoke')[1]}
    assert all(dev[key] == rec for key, rec in pilot.items())
    print('SITE production geometry: 631 signed KSDD2 AP192 orders and U53 exact, 16 shared smoke references')


if __name__ == '__main__':
    if sys.argv[1:] == ['--dev']:
        verify_development_geometry()
    else:
        unittest.main()
