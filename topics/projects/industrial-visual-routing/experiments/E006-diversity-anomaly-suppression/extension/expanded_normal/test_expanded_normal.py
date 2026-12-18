"""CPU regression checks for the P16 scientific paths and resume contract."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import en_plan as plan
from bank_response import route as p1_route
from common6 import csv_rows, digest, hashfile, HERE, keyset, put
import contract6
from dispatch import isolate
from en_routes import ENDPOINTS, FRESH, SHORT, SHORT_ARM, missing, response_arms, route, short_axes, short_distinct
from en_session import SAME_INPUT, join_responses
from en_fleet import released
from en_audit import validate_payload
import extra_routes
import features6
import en_d1


def entry(order, yes=-.25):
    order = [int(v) for v in order]
    return dict(selected=sorted(order), selection_order=order, position_hash='a' * 64,
                yes=yes, no=-1., s=yes + 1., raw='Yes', first_id=12, generated_ids=[12, 4], nt=2,
                stop='eos', layer_lengths=[229] * 28, kv_shape=[1, 4, 229, 128],
                kv_bytes=28 * 2 * 4 * 229 * 128 * 2)


def data(n, width=16):
    gen = torch.Generator().manual_seed(723)
    return features6.normalize(torch.randn(n * 576, width, generator=gen))


class ExpandedTests(unittest.TestCase):
    def test_d1_catches_matrix_hash_and_tied_neighbor_order(self):
        x = data(1)
        index = torch.arange(20)[None, :].expand(576, -1)
        nearest = torch.zeros((576, 20))
        encoded = en_d1.capture(x, x, x @ x.T, index, nearest)
        evidence = dict(d1=encoded, gram=encoded['gram']['sha256'],
                        maps=dict(a0=contract6.packet(nearest[:, 0].numpy())))
        subject = en_d1.arrays(evidence, 11)
        self.assertTrue(np.array_equal(subject['indices'], index.numpy()))
        with self.assertRaisesRegex(ValueError, 'D1 payload'):
            en_d1.decode('residual_10', dict(encoded['residual_10'], sha256='0' * 64))
        encoded['indices'] = en_d1.encode('indices', subject['indices'][:, ::-1])
        with self.assertRaisesRegex(ValueError, 'D1 neighbor'):
            en_d1.arrays(evidence, 11)

    def test_authoritative_inventory_and_absence(self):
        original = tuple(row['id'] for row in csv_rows(HERE / 'matrix.csv') if row['id'] != 'D')
        grid = tuple(row['arm'] for row in csv_rows(HERE / 'extension/grid.csv') if row['source'] == 'new')
        self.assertEqual(ENDPOINTS, original + grid)
        self.assertEqual(191, len(FRESH))
        self.assertEqual(225, len(plan.ARMS))
        self.assertEqual({SHORT_ARM}, set(FRESH) - set(response_arms(*SHORT)))
        self.assertEqual(191, len(response_arms('KSDD2', 'surface')))

    def test_partitions_consume_pilot_once(self):
        keys = {}
        for phase in ('pilot', 'full'):
            for ds, cat, first, stop in plan.partitions(phase):
                for held in range(first, stop):
                    k = (ds, cat, held)
                    self.assertNotIn(k, keys)
                    keys[k] = phase
        all_ids = {(s['source'], s['category'], held) for s, held in plan.identities('full')}
        self.assertEqual(set(keys), all_ids)
        self.assertEqual({(*SHORT, 0), (*SHORT, 1)}, {k for k, phase in keys.items() if phase == 'pilot'})
        self.assertEqual(167304, sum(len(response_arms(ds, cat)) for ds, cat, _ in keys))
        self.assertEqual(5347, sum(len(response_arms(ds, cat)) for ds, cat, i in keys if i == 0))

    def test_short_distinct_uses_exactly_one_row_per_remaining_image(self):
        bank = data(11)
        unit = data(1)
        closest = short_distinct(unit, bank)
        naive = (1. - (unit @ bank.T).clamp(-1., 1.)).reshape(576, 11, 576)
        values, rows = naive.min(dim=2)
        expected = values.argsort(dim=1, stable=True)
        self.assertTrue(torch.equal(closest, expected * 576 + rows.gather(1, expected)))
        self.assertTrue(torch.equal((closest // 576).sort(dim=1).values, torch.arange(11).expand(576, -1)))

    def test_short_axes_match_archived_valid_paths(self):
        bank = data(11)
        unit = data(1)
        a0, _, indices = features6.stable_neighbors(unit, bank, k=1024)
        distinct = short_distinct(unit, bank)
        args = dict(x=unit, bank=bank, indices=indices, a0=a0, sim=unit @ unit.T,
                    a16=a0.flip(0), ref16=(-a0).clamp(-1, 1))
        actual, stats = short_axes(**args, distinct=distinct)
        # The archived API requires width 12. In this synthetic test only,
        # an arbitrary 12th row is read by I_12 and no compared endpoint.
        shape_only = torch.cat((distinct, distinct[:, :1]), dim=1)
        expected, evidence = extra_routes.select(**args, distinct=shape_only)
        self.assertEqual(set(actual), set(expected) - {SHORT_ARM})
        for a in actual:
            np.testing.assert_array_equal(actual[a], expected[a], err_msg=a)
            self.assertEqual(stats[a], evidence[a])

    def test_full_native_path_and_p1_aliases(self):
        for images in (12, 32):
            with self.subTest(images=images):
                gen = torch.Generator().manual_seed(321 + images)
                merger = torch.randn(images * 576, 32, generator=gen)
                levels = {k: torch.randn(images * 2304, 8, generator=gen) for k in features6.BLOCKS}
                bank = SimpleNamespace(merger=merger, unit=features6.normalize(merger),
                                       layers={k: features6.normalize(v) for k, v in levels.items()})
                held = int(images == 32)
                query = merger[held * 576:(held + 1) * 576]
                blocks = {k: v[held * 2304:(held + 1) * 2304] for k, v in levels.items()}
                old, maps, first = p1_route(query, blocks, bank, held)
                prior = dict(maps=maps, outputs={a: {'selection_order': v.tolist()} for a, v in old.items()})

                def nested_maps(unit, reduced, a0):
                    self.assertEqual(len(reduced), (images - 1) * 576)
                    self.assertTrue(torch.equal(reduced, torch.cat((bank.unit[:held * 576],
                                                                  bank.unit[(held + 1) * 576:]))))
                    sha = 'a' * 64
                    evidence = dict(pca_center=sha, pca_basis=sha, pca_spectrum=sha, inner_loo=sha,
                                    pca_orthogonality=1.e-6,
                                    local_windows={str(n): sha for n in features6.WINDOWS})
                    return ({n: a0 for n in features6.RANKS}, {n: a0 for n in features6.WINDOWS}, evidence)

                with patch('en_routes.nested_a', side_effect=nested_maps):
                    orders, diagnostics, evidence, _ = route(query, blocks, bank, held, prior, images == 12)
                self.assertEqual(first, int(held == 0))
                self.assertEqual(set(orders), set(ENDPOINTS) - ({SHORT_ARM} if images == 12 else set()))
                for a in plan.p1.ARMS:
                    np.testing.assert_array_equal(orders[a], old[a])
                self.assertTrue(all(evidence['maps'][k] == v for k, v in maps.items()))
                if images == 12:
                    self.check_payload(orders, diagnostics, evidence, maps)

    def check_payload(self, orders, diagnostics, evidence, maps):
        references = plan.groups()[SHORT]
        sample = references[0]
        absent = missing(*SHORT)
        fresh = response_arms(*SHORT)
        mapping = {k: 'a' * 64 for k in ('input_hash', 'visual_hash', 'position_hash')}
        bank = dict(sha256='b' * 64, bank_hash='c' * 64, order=[mapping])
        job = dict(run='unit', phase='pilot', experiment='d' * 64, reference=dict(bank=bank['sha256']),
                   missing=absent)
        prior = dict(outputs={a: entry(orders[a]) for a in plan.p1.ARMS}, maps=maps, mapping=mapping)
        carried = dict(outputs={a: entry(orders['AN']) for a in plan.p5.ARMS}, mapping=mapping)
        new = {a: entry(orders[a]) for a in fresh}
        _, equal_sets = join_responses(prior['outputs'], carried['outputs'], new)
        first, second = dict(sha='e' * 64), dict(sha='f' * 64)
        row = dict(**{k: sample[k] for k in SAME_INPUT}, image=sample['sha256'], held=0,
                   run=job['run'], phase=job['phase'], experiment=job['experiment'], fingerprint=digest(job),
                   start=1, end=2, bank=bank['bank_hash'], library=bank['sha256'], mapping=mapping,
                   membership=keyset(references[1:]), template=references[1]['id'],
                   excluded=dict(id=sample['id'], group_id=sample['group_id'],
                                 merger_rows=[0, 576], block_rows=[0, 2304]),
                   sources=dict(p1=first['sha'], p5=second['sha']), missing=absent,
                   outputs=new, timings=dict(by_arm={a: .1 for a in fresh}), equal_sets=equal_sets,
                   repeats={a: digest(v) for a, v in new.items()},
                   trajectory=digest({a: v.tolist() for a, v in orders.items()}),
                   evidence=evidence, diagnostics=diagnostics)
        values, bound, calls, repeats = validate_payload(row, job, sample, 0,
                                                         (first, second, prior, carried), bank)
        self.assertEqual((len(values), calls, repeats), (225, 190, 190))
        self.assertTrue(np.isnan(values[plan.ARMS.index(SHORT_ARM)]))
        self.assertEqual(bound['missing'], absent)
        wrong = {a: v.tolist() for a, v in orders.items()}
        wrong['D1_neighbors_10'].reverse()
        with self.assertRaisesRegex(ValueError, 'D1 reconstruction'):
            en_d1.verify(evidence, 11, wrong, diagnostics)
        with self.assertRaisesRegex(ValueError, 'whole-image exclusion'):
            validate_payload({**row, 'membership': keyset(references)}, job, sample, 0,
                             (first, second, prior, carried), bank)
        with self.assertRaisesRegex(ValueError, 'reverse replay'):
            validate_payload({**row, 'repeats': {}}, job, sample, 0,
                             (first, second, prior, carried), bank)

    def test_nested_pca_and_a5_take_only_outer_remainder(self):
        import en_routes

        unit, reduced = data(1), data(3)
        a0, _, _ = features6.stable_neighbors(unit, reduced, k=20)
        original_fit = features6.fit_pca
        with patch('en_routes.features6.fit_pca', side_effect=lambda x: original_fit(x, 16)) as fit,              patch('en_routes.features6.pca_scores',
                   wraps=lambda x, c, b: original_pca(x, c, b, (16,))) as scores:
            a4, a5, info = en_routes.nested_a(unit, reduced, a0)
        self.assertIs(fit.call_args.args[0], reduced)
        self.assertIs(scores.call_args.args[0], unit)
        self.assertEqual(a4[16].dtype, torch.float32)
        reshape = reduced.view(3, 576, -1)
        inner = torch.stack([1 - (x @ torch.cat((reshape[:i], reshape[i+1:]), dim=0).flatten(0, 1).T)
                            .amax(dim=1).clamp(-1, 1) for i, x in enumerate(reshape)])
        for side, actual in a5.items():
            mean, std = features6.local_stats(inner, side)
            torch.testing.assert_close(actual, (a0 - mean) / std.clamp_min(1.e-6), rtol=0, atol=1.e-5)
        self.assertEqual(len(info['pca_center']), 64)

    def test_same_set_must_produce_same_complete_response(self):
        normal, reverse = entry(range(192)), entry(range(191, -1, -1))
        joined, n = join_responses({'P1': normal}, {'P5': reverse}, {'new': normal})
        self.assertEqual((len(joined), n), (3, 1))
        with self.assertRaisesRegex(ValueError, 'same set'):
            join_responses({'P1': normal}, {'new': entry(range(192), yes=-.5)})
        with self.assertRaisesRegex(ValueError, 'duplicate endpoint'):
            join_responses({'P1': normal}, {'P1': reverse})

    def test_p10_historical_failed_slot_requires_exact_signed_replacement(self):
        with tempfile.TemporaryDirectory(dir=plan.ROOT) as scratch:
            root = Path(scratch)
            predecessor = SimpleNamespace(F=root, SLOTS=root / 'slots', FAILED=root / 'failed',
                                          DONE=root / 'completed')
            slot = predecessor.SLOTS / 'g0-99'
            key = 'old.json'
            job = dict(phase='dev', query='locked')
            fp = digest(job)
            failure = root / 'attempts' / 'attempt-001'
            replacement = root / 'attempts' / 'attempt-002'
            task = dict(key=key, job=job, fingerprint=fp, physical=0, slot=slot.name, attempt=str(failure))
            put(slot / 'start.json', dict(physical=0))
            self.assertIsNone(released(predecessor))
            put(slot / 'end.json', dict(rc=1))
            put(slot / 'job-00001.json', task)
            put(failure / 'task.json', task)
            put(predecessor.FAILED / (key + '.99'), dict(job=job, fingerprint=fp))
            (root / 'events.jsonl').write_text(
                '{"event":"failed","key":"old.json","attempt":"attempt-001","gpu":0,"rc":1}\n')
            self.assertIsNone(released(predecessor))
            done = replacement / 'done.json'
            put(done, dict(fingerprint=fp))
            record = dict(job=job, attempt=str(replacement), sha256=hashfile(done), fingerprint=fp)
            put(predecessor.DONE / key, {**record, 'fingerprint': 'changed'})
            self.assertIsNone(released(predecessor))
            (predecessor.DONE / key).unlink()
            put(predecessor.DONE / key, record)
            audit = released(predecessor)
            self.assertEqual(audit[slot.name]['returncode'], 1)
            self.assertEqual(audit[slot.name]['marker_sha256'], hashfile(done))
            self.assertEqual(audit[slot.name]['failures'][key + '.99'],
                             hashfile(predecessor.FAILED / (key + '.99')))

    def test_resume_uses_same_receipt_and_completed_job_never_enqueues(self):
        with tempfile.TemporaryDirectory(dir=plan.ROOT) as scratch:
            root = Path(scratch)
            task_root = root / 'runs' / 'shard'
            first, second = task_root / 'attempt-001', task_root / 'attempt-002'
            first.mkdir(parents=True)
            second.mkdir()
            job = dict(phase='pilot', view='same frozen inputs')
            fp = digest(job)
            sample = dict(id='normal-example', fingerprint=fp)
            with patch.object(contract6, 'R', root):
                receipt = contract6.save_row(first, 0, sample, fp)
                self.assertEqual(contract6.recover(second, 0, sample, fp), receipt)
                with self.assertRaisesRegex(ValueError, 'recovery identity'):
                    contract6.recover(second, 0, {'id': 'wrong'}, fp)
                self.assertIsNone(contract6.recover(second, 1, sample, fp))
            queue = isolate()
            queue.F = root / 'fleet'
            for field in ('P', 'DONE', 'ACTIVE', 'FAILED', 'SLOTS', 'CONTROL'):
                setattr(queue, field, queue.F / getattr(queue, field).name)
            self.assertTrue(queue.enqueue('unit.json', job))
            self.assertFalse(queue.enqueue('unit.json', job))
            (queue.P / 'unit.json').rename(queue.DONE / 'unit.json')
            self.assertFalse(queue.enqueue('unit.json', job))
            with self.assertRaisesRegex(ValueError, 'changed job'):
                queue.enqueue('unit.json', {**job, 'phase': 'full'})
            self.assertFalse(any(queue.P.iterdir()))


original_pca = features6.pca_scores


if __name__ == '__main__':
    unittest.main()
