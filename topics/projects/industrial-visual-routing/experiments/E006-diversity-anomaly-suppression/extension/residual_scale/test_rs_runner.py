"""CPU checks for P25 routing, parent evidence, process provenance and release gates."""

import copy
import fcntl
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from extension.residual_scale import rs_accept, rs_fleet, rs_plan, rs_process, rs_routes, rs_session
from common6 import digest
from contract6 import pack_edges, packet
import en_d1
import features6
from site_session import same_set_evidence


def reply(order):
    order = list(map(int, order))
    selected = sorted(order)
    score = sum(selected) / 100_000 - 1
    return dict(selected=selected, selection_order=order, position_hash='f' * 64,
                yes=score, no=0., s=score, raw='reply', first_id=34, generated_ids=[34],
                nt=1, stop='eos', layer_lengths=[229] * 28, kv_shape=[1, 4, 229, 128],
                kv_bytes=28 * 2 * 4 * 229 * 128 * 2)


def fixture():
    rng = torch.Generator().manual_seed(101)
    x = features6.normalize(torch.randn(576, 20, generator=rng))
    bank = features6.normalize(torch.randn(6336, 20, generator=rng))
    a0, distances, indices = features6.stable_neighbors(x, bank, k=1024)
    raw = rs_routes.geometry(x, bank, indices, a0)
    matrices = rs_routes.decode_geometry(raw)
    orders, diagnostics = rs_session.choose(raw)
    outputs = {a: reply(orders[a]) for a in rs_routes.ARMS}
    controls = {a: reply(orders[a]) for a in rs_routes.ANCHORS}
    controls['matched-set'] = reply(orders['RS000'][::-1])
    fallback = diagnostics[rs_session.D1]
    sample = dict(id='s', group_id='g', sha256='00', source='KSDD2', category='surface', split='dev')
    job = dict(phase='smoke', run='run', experiment='protocol', reference={'bank': 'bank-receipt'})
    expected = dict(mapping={'input': 1}, bank='bank', library='bank-receipt', normal=None, held=None,
                    bindings={'e006': 'older', 'f155': 'factorial'}, a0=packet(a0.numpy()), controls=controls,
                    archive_edges=pack_edges(torch.from_numpy(matrices['gram'].copy())),
                    archive_geometry=None, top1024=raw['top1024'], bank_rows=len(bank),
                    d1=dict(rank_scale_fallback_steps=fallback['d_fallback'],
                            small_residual_fallback_cells=fallback['small_residual_fallback_cells']),
                    anchor_diagnostics={a: diagnostics[a] for a in rs_routes.ANCHORS if a != rs_session.D1})
    nearby = dict(bank_rows=len(bank), reduced_bank=None,
                  all_indices_sha256=features6.tensor_hash(indices),
                  all_distances_sha256=features6.tensor_hash(distances),
                  prefix_indices=en_d1.encode('indices', indices[:, :20].numpy()),
                  prefix_distances=en_d1.encode('nearest', distances[:, :20].numpy()))
    witnesses = rs_session.witness_evidence(orders, diagnostics, expected)
    reverse = list(reversed(rs_routes.ARMS))
    row = dict(image=sample['sha256'], **{name: sample[name] for name in rs_session.IDENTITY},
               phase=job['phase'], run=job['run'], experiment=job['experiment'], fingerprint=digest(job),
               **{name: expected[name] for name in ('mapping', 'bank', 'library', 'held', 'normal', 'bindings')},
               start=1., end=2., geometry=raw, neighbors=nearby, outputs=outputs, diagnostics=diagnostics,
               witnesses=witnesses, same_sets=same_set_evidence(controls, outputs),
               forward_order=list(rs_routes.ARMS), repeats={a: digest(outputs[a]) for a in reverse},
               reverse_order=reverse, reverse=dict(geometry_sha256=raw['sha256'], neighbors_sha256=digest(nearby),
                                                   witnesses_sha256=digest(witnesses)),
               timings=dict(input=.1, routing=.1, readout=.5, reverse=.5,
                            by_arm={a: .25 for a in rs_routes.ARMS}))
    return row, sample, job, expected, orders, matrices


class PayloadTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = fixture()

    def validate(self, row, expected=None, device='cpu'):
        _, sample, job, original, *_ = self.fixture
        with patch.object(rs_plan, 'reverse_required', return_value=True):
            return rs_accept.validate_payload(row, sample, None, job, original if expected is None else expected,
                                              digest(job), device=device)

    def test_exact_route_readout_and_signed_aliases(self):
        row, _, _, _, _, _ = self.fixture
        signed = json.loads(json.dumps(row, sort_keys=True))
        scores, repeats, aliases, witness_pairs = self.validate(signed)
        self.assertEqual(scores, [row['outputs'][a]['s'] for a in rs_routes.ARMS])
        self.assertEqual(repeats, 71)
        self.assertGreaterEqual(aliases, 1)
        names = set(rs_routes.ANCHORS)
        self.assertEqual(witness_pairs, sum(len(names.intersection(other)) for other in row['same_sets']['aliases'].values()))
        self.assertEqual(set(signed['outputs']), set(rs_routes.ARMS))
        self.assertEqual(set(signed['witnesses']), names)
        with self.assertRaisesRegex(ValueError, 'device'):
            self.validate(signed, device='cuda')

    def test_corrupt_identity_diagnostic_and_reverse_receipts(self):
        row, _, _, expected, _, _ = self.fixture
        diagnostics = dict(row['diagnostics'], RS000={'changed': 0})
        reverse = dict(row['reverse'], geometry_sha256='a' * 64)
        mutations = [(dict(row, bindings={}), expected, 'ancestry'),
                     (dict(row, diagnostics=diagnostics), expected, 'diagnostics'),
                     (dict(row, reverse=reverse), expected, 'reverse'),
                     (dict(row, reverse_order=row['forward_order']), expected, 'reverse'),
                     (row, dict(expected, top1024='a' * 64), 'top1024'),
                     (row, dict(expected, a0=packet(np.zeros(576, dtype=np.float32))), 'A0')]
        for actual, parents, marker in mutations:
            with self.subTest(marker=marker), self.assertRaisesRegex(ValueError, marker):
                self.validate(actual, expected=parents)

    def test_archived_witnesses_match_all_steps_and_same_set_reply(self):
        row, _, _, expected, _, _ = self.fixture
        name = rs_routes.ANCHORS[0]
        old = expected['controls'][name]
        changed = dict(expected['controls'], **{name: dict(old, selection_order=old['selection_order'][::-1])})
        with self.assertRaisesRegex(ValueError, 'anchor order or selected set'):
            self.validate(row, expected=dict(expected, controls=changed))
        reply = expected['controls']['matched-set']
        changed = dict(expected['controls'], **{'matched-set': dict(reply, raw='changed response')})
        with self.assertRaisesRegex(ValueError, 'different readout on identical input'):
            self.validate(row, expected=dict(expected, controls=changed))

    def test_whole_image_geometry_matches_p16_records_byte_for_byte(self):
        row, _, _, expected, _, decoded = self.fixture
        geometry, nearby = row['geometry'], row['neighbors']
        residual = np.float32(1) - decoded['residual_gram']
        d1 = dict(gram=en_d1.encode('gram', decoded['gram']), indices=nearby['prefix_indices'],
                  nearest=nearby['prefix_distances'], residual_5=en_d1.encode('residual_5', residual),
                  residual_10=en_d1.encode('residual_10', residual))
        archived = dict(d1=d1, gram=geometry['gram']['sha256'], maps={'a0': expected['a0']},
                        loo_bank='e' * 64, nearest_indices=nearby['all_indices_sha256'],
                        nearest_distances=nearby['all_distances_sha256'])
        parent = dict(expected, held=0, archive_geometry=archived)
        nearby = dict(nearby, reduced_bank=archived['loo_bank'])
        rs_session.check_geometry(geometry, nearby, parent, device='cpu')
        for field in ('reduced_bank', 'all_indices_sha256', 'all_distances_sha256'):
            bad = dict(nearby, **{field: 'a' * 64})
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'P16 exact GPU'):
                rs_session.check_geometry(geometry, bad, parent, device='cpu')
        wrong = dict(d1, residual_10=en_d1.encode('residual_10', np.zeros_like(residual)))
        with self.assertRaisesRegex(ValueError, 'P16 exact GPU'):
            rs_session.check_geometry(geometry, nearby, dict(parent, archive_geometry=dict(archived, d1=wrong)),
                                      device='cpu')

    def test_worker_reprepares_and_infers_every_arm_in_each_order(self):
        row, sample, _, expected, _, _ = self.fixture
        session = object.__new__(rs_session.ResidualScale)
        session.arms = rs_routes.ARMS
        session.parents = Mock()
        session.parents.get.return_value = expected
        session.engine = object()
        session.base = object()
        session.prepare = Mock(side_effect=[
            ('original', expected['mapping'], row['geometry'], row['neighbors']),
            ('fresh', expected['mapping'], copy.deepcopy(row['geometry']), copy.deepcopy(row['neighbors'])),
        ])
        session.infer = Mock(side_effect=lambda _sample, _inp, _arm, order: reply(order))
        with (patch.object(rs_plan, 'reverse_required', return_value=True),
              patch.object(rs_session, 'trace_positions') as trace,
              patch.object(rs_session, 'trace_identity')):
            result = session.score(sample, SimpleNamespace(hash=expected['bank'], signature=expected['library']), 'smoke', None)
        self.assertEqual([call.args[-1] for call in session.prepare.call_args_list], [False, True])
        self.assertEqual([call.args[2] for call in session.infer.call_args_list],
                         [*rs_routes.ARMS, *reversed(rs_routes.ARMS)])
        self.assertEqual([call.args[1] for call in session.infer.call_args_list],
                         ['original'] * 71 + ['fresh'] * 71)
        self.assertEqual(trace.call_count, 1)
        self.assertEqual(result['reverse'], row['reverse'])
        self.assertEqual(result['witnesses'], row['witnesses'])


class ReleaseTest(unittest.TestCase):
    def test_nine_signed_phases_with_drained_watcher_and_worker(self):
        prior = rs_plan.wc_plan
        with tempfile.TemporaryDirectory(dir='/tmp') as folder:
            root = Path(folder)
            queue = SimpleNamespace(F=root, CONTROL=root / 'control', P=root / 'pending',
                                    ACTIVE=root / 'active')
            for path in (queue.CONTROL, queue.P, queue.ACTIVE):
                path.mkdir()
            (queue.CONTROL / 'stop').touch()
            watcher = root / 'scheduler.lock'
            watcher.touch()
            protocol = root / 'protocol.json'
            seal = dict(experiment='historical')
            protocol.write_text(json.dumps(dict(spec=seal, stamp=digest(seal))))
            protocol.chmod(0o400)
            with (patch.object(rs_fleet, 'predecessor', queue),
                  patch.object(rs_fleet, 'unresolved', return_value=False) as unresolved,
                  patch.object(rs_fleet, 'released', return_value={'slot': {'rc': 0}}) as released,
                  patch.object(rs_fleet, 'run_dir', side_effect=lambda tag: root / tag),
                  patch.object(prior, 'LOCK', protocol),
                  patch.object(prior, 'identities', return_value=[({}, None)]),
                  patch.object(prior, 'query_keys', return_value='keys')):
                self.assertIsNone(rs_fleet.predecessor_release())
                for phase, ds in prior.PHASES:
                    stage = root / prior.tag(phase, ds)
                    stage.mkdir()
                    files = {}
                    for filename, key in (('jobs.json', 'jobs_sha256'), ('index.json', 'index_sha256'),
                                          ('scores.npy', 'scores_sha256')):
                        artifact = stage / filename
                        artifact.write_text(filename)
                        artifact.chmod(0o400)
                        files[key] = prior.file_hash(artifact)
                    if phase == 'cal':
                        path = stage / 'cuts.json'
                        path.write_text(ds)
                        path.chmod(0o400)
                        files['cuts_sha256'] = prior.file_hash(path)
                    if phase == 'test':
                        files['cuts_sha256'] = prior.file_hash(root / prior.tag('cal', ds) / 'cuts.json')
                    marker = stage / 'accepted.json'
                    marker.write_text(json.dumps(dict(run=stage.name, phase=phase, dataset=ds,
                                                      images=1, order='keys', experiment=digest(seal),
                                                      protocol=prior.file_hash(protocol),
                                                      arms=prior.columns(phase), **files)))
                    marker.chmod(0o400)
                with watcher.open('r') as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    self.assertIsNone(rs_fleet.predecessor_release())
                self.assertEqual(len(rs_fleet.predecessor_release()['phases']), 9)
                released.return_value = None
                self.assertIsNone(rs_fleet.predecessor_release())
                released.return_value = {'slot': {'rc': 0}}
                unresolved.return_value = True
                self.assertIsNone(rs_fleet.predecessor_release())
                unresolved.return_value = False
                (queue.ACTIVE / 'active.json').touch()
                self.assertIsNone(rs_fleet.predecessor_release())
                (queue.ACTIVE / 'active.json').unlink()
                path = root / prior.tag('cal', 'KSDD2') / 'cuts.json'
                path.chmod(0o600)
                self.assertIsNone(rs_fleet.predecessor_release())

    def test_original_lane_hash_and_p25_wrapper_provenance(self):
        key, job = '00-residual-scale-smoke-0000.json', {'sample': 1}
        fp = digest(job)
        with tempfile.TemporaryDirectory(dir='/tmp') as folder:
            root = Path(folder)
            slot = root / 'g0-123'
            slot.mkdir()
            attempt = root / 'attempt-001'
            attempt.mkdir()
            task = dict(attempt=str(attempt), key=key, job=job, fingerprint=fp,
                        slot=slot.name, physical=0, uuid='gpu')
            begin = dict(time=3., state=dict(uuid='gpu', pids=[10]), pid=10, slot=slot.name)
            sources = {'../operations/lane6.py': 'base', 'lane6.py': 'wrapper'}
            before = dict(time=2., physical=0, state=dict(uuid='gpu', pids=[]), pid=10,
                          authorization='current', sources=sources, lane_sha='base',
                          command=['python', '-B', '-u', str(rs_plan.DIR / 'lane6.py'), str(slot)])
            for where, data in [(attempt / 'task.json', task), (attempt / 'begin.json', begin),
                                (slot / 'start.json', dict(start=1., physical=0, uuid='gpu')),
                                (slot / 'before.json', before), (slot / 'pid.json', {'pid': 10}),
                                (slot / 'end.json', {'end': 4.})]:
                where.write_text(json.dumps(data))
            with (patch.object(rs_accept.fleet, 'SLOTS', root),
                  patch.object(rs_plan, 'operational_sources', return_value=dict(sources))):
                inv = {'0': {'uuid': 'gpu'}}
                self.assertEqual(rs_accept._origin(attempt, key, job, fp, inv, 'current'), (task, begin, 4.))
                for change in (dict(before, lane_sha='wrapper'), dict(before, authorization='older'),
                               dict(before, command=['python', str(root / 'lane6.py'), str(slot)])):
                    (slot / 'before.json').write_text(json.dumps(change))
                    with self.assertRaisesRegex(ValueError, 'provenance'):
                        rs_accept._origin(attempt, key, job, fp, inv, 'current')

    def test_repeated_submit_follows_queue_transitions(self):
        queue = SimpleNamespace(P=Path('pending'), ACTIVE=Path('active'), DONE=Path('completed'),
                                enqueue=Mock(return_value=True))
        key, job = '00-residual-scale-smoke-0000.json', {'sample': 1}
        record = {'job': job, 'fingerprint': digest(job)}
        with (patch.object(rs_process, 'fleet', queue),
              patch.object(rs_process, 'load', side_effect=[FileNotFoundError, FileNotFoundError, record])
              as read):
            self.assertFalse(rs_process.enqueue_job(key, job))
        self.assertEqual([call.args[0].parent for call in read.call_args_list],
                         [queue.P, queue.ACTIVE, queue.DONE])
        queue.enqueue.assert_not_called()


if __name__ == '__main__':
    unittest.main()
