"""CPU receipt, replay and release checks with an injectable selector."""

import base64
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from extension.spatial_coverage import wc_accept, wc_fleet, wc_plan, wc_process, wc_session
from common6 import digest
from site_session import same_set_evidence


def reply(order, score):
    order = [int(row) for row in order]
    return dict(selected=sorted(order), selection_order=order, position_hash='f' * 64,
                yes=score, no=0., s=score, raw='reply', first_id=34, generated_ids=[34],
                nt=1, stop='eos', layer_lengths=[229] * 28, kv_shape=[1, 4, 229, 128],
                kv_bytes=28 * 2 * 4 * 229 * 128 * 2)


def response_fixture():
    gram = np.eye(576, dtype=np.float32)
    ap = np.arange(576, dtype=np.float32)
    signal = np.arange(576, dtype=np.float64)
    first = np.arange(192, dtype=np.int64)
    alt = np.arange(1, 193, dtype=np.int64)
    arms = ('mock-pure', 'mock-weighted')
    plain = reply(first, 0.75)
    outputs = {arms[0]: reply(first[::-1], 0.75), arms[1]: reply(alt, -1.)}
    stats = {'first': 0, 'last_gain': 1.}
    diagnostics = {arms[0]: dict(first=int(first[-1])), arms[1]: dict(signal=float(signal[-1]))}

    def route(actual_gram, actual_ap, actual_signal):
        np.testing.assert_array_equal(actual_gram, gram)
        np.testing.assert_array_equal(actual_ap, ap)
        np.testing.assert_array_equal(actual_signal, signal)
        return {arms[0]: first[::-1], arms[1]: alt}, diagnostics

    def facility(actual_gram):
        np.testing.assert_array_equal(actual_gram, gram)
        return first, stats

    sample = dict(id='s', group_id='g', sha256='00', source='KSDD2', category='surface', split='dev')
    job = dict(phase='smoke', run='run', experiment='protocol', reference={'bank': 'bank-receipt'})
    expected = dict(ap=ap, signal=signal, mapping={'input': 1}, bank='bank', library='bank-receipt',
                    held=None, normal=None, bindings={'p17': 'older'}, plain=plain, plain_diagnostics=stats,
                    controls={wc_session.PLAIN: plain})
    row = dict(image=sample['sha256'], **{name: sample[name] for name in wc_session.IDENTITY},
               phase=job['phase'], run=job['run'], experiment=job['experiment'], fingerprint=digest(job),
               **{name: expected[name] for name in ('mapping', 'bank', 'library', 'held', 'normal', 'bindings')},
               start=1., end=2., gram=wc_session.pack_gram(gram), outputs=outputs, diagnostics=diagnostics,
               p5_plain=wc_session.p5_evidence(gram, expected, outputs, facility),
               same_sets=same_set_evidence(expected['controls'], outputs), forward_order=list(arms),
               repeats={arm: digest(outputs[arm]) for arm in reversed(arms)},
               reverse_order=list(reversed(arms)), reverse_gram_sha256=wc_session.gram_sha(gram), timings=dict(input=.1, routing=.1, readout=.5,
                   reverse=.5, by_arm={arm: .25 for arm in arms}))
    return row, sample, job, expected, SimpleNamespace(ARMS=arms, choose=route), facility


class GramTest(unittest.TestCase):
    def test_float32_bytes_are_preserved(self):
        fortran = np.asfortranarray(np.eye(576, dtype=np.float32))
        fortran[1, 2] = np.float32(-0.)
        fortran[2, 1] = np.nextafter(np.float32(0.), np.float32(1.))
        packet = wc_session.pack_gram(fortran)
        decoded = wc_session.unpack_gram(json.loads(json.dumps(packet)))
        self.assertEqual(np.dtype('<f4'), decoded.dtype)
        self.assertFalse(decoded.flags.writeable)
        self.assertEqual(fortran.tobytes(order='C'), decoded.tobytes(order='C'))

    def test_gram_detects_mutated_or_truncated_bytes(self):
        packet = wc_session.pack_gram(np.eye(576, dtype=np.float32))
        original = base64.b64decode(packet['data'])
        corrupted = bytearray(original)
        corrupted[17] ^= 1
        for raw in (bytes(corrupted), original[:-1]):
            with self.subTest(length=len(raw)), self.assertRaisesRegex(ValueError, 'Gram'):
                wc_session.unpack_gram(dict(packet, data=base64.b64encode(raw).decode()))

    def test_gram_validation_rejects_reduced_precision(self):
        for value in (np.eye(576, dtype=np.float16), np.eye(576, dtype=np.float64),
                      np.eye(575, dtype=np.float32), np.full((576, 576), np.nan, dtype=np.float32)):
            with self.assertRaisesRegex(ValueError, 'Gram'):
                wc_session.pack_gram(value)


class RunnerTest(unittest.TestCase):
    def test_raw_payload_accepts_reverse_replay_and_different_scores_on_different_sets(self):
        row, sample, job, expected, router, facility = response_fixture()
        row = json.loads(json.dumps(row, sort_keys=True))
        with patch.object(wc_plan, 'reverse_required', return_value=True):
            values, repeated, aliases, plain_matches = wc_accept.validate_payload(
                row, sample, None, job, expected, digest(job), router=router, plain_facility=facility)
        self.assertEqual([.75, -1.], values)
        self.assertEqual((2, 1, 1), (repeated, aliases, plain_matches))

    def test_receipt_provenance_and_reverse_order_mismatch(self):
        row, sample, job, expected, router, facility = response_fixture()
        changed = [
            (dict(row, bindings={'p17': 'other'}), 'ancestry'),
            (dict(row, diagnostics=dict(row['diagnostics'], **{router.ARMS[1]: {'signal': 0.}})),
             'diagnostics'),
            (dict(row, reverse_order=row['forward_order']), 'reverse'),
            (dict(row, reverse_gram_sha256='0' * 64), 'reverse'),
        ]
        with patch.object(wc_plan, 'reverse_required', return_value=True):
            for invalid, marker in changed:
                with self.subTest(marker=marker), self.assertRaisesRegex(ValueError, marker):
                    wc_accept.validate_payload(invalid, sample, None, job, expected, digest(job),
                                               router=router, plain_facility=facility)

    def test_plain_requires_exact_archive_order_and_answer_on_the_same_set(self):
        row, _, _, expected, _, facility = response_fixture()
        gram = wc_session.unpack_gram(row['gram'])
        first = expected['plain']['selection_order']
        with self.assertRaisesRegex(ValueError, 'FL_plain order'):
            wc_session.p5_evidence(gram, expected, row['outputs'],
                                  lambda g: (np.asarray(first[::-1]), expected['plain_diagnostics']))
        with self.assertRaisesRegex(ValueError, 'mismatch on yes'):
            wc_session.p5_evidence(gram, expected, {'same': reply(first, -1.)}, facility)

    def test_selector_requires_every_arm_and_unique_int64_rows(self):
        row, _, _, expected, router, _ = response_fixture()
        gram = wc_session.unpack_gram(row['gram'])
        routes, stats = router.choose(gram, expected['ap'], expected['signal'])
        for changed, diagnostic, marker in (
            ({}, stats, 'inventory'),
            (routes, {}, 'inventory'),
            (dict(routes, **{router.ARMS[0]: np.zeros(192, dtype=np.int64)}), stats, 'order'),
            (dict(routes, **{router.ARMS[0]: np.arange(192, dtype=np.int32)}), stats, 'order'),
        ):
            invalid = SimpleNamespace(ARMS=router.ARMS, choose=lambda *args: (changed, diagnostic))
            with self.subTest(marker=marker), self.assertRaisesRegex(ValueError, marker):
                wc_session.choose(gram, expected['ap'], expected['signal'], invalid)

    def test_parent_join_checks_raw_vectors_and_signed_scores(self):
        row, sample, _, expected, _, _ = response_fixture()
        base = dict(expected, ancestry={'base': 'run'}, baseline_top6=3,
                    order=np.arange(192), original_values=np.arange(len(wc_plan.ALL)))
        baseline = dict(ap=wc_session.packet(base['ap']), signal=wc_session.packet(base['signal']),
                        order=base['order'].tolist(), top6=base['baseline_top6'])
        site = dict(row, run='p17-run', experiment='p17', ancestry=base['ancestry'],
                    baseline=baseline, outputs={'site-readout': reply(np.arange(1, 193), -.25)})
        p5 = dict(row, run='p5-run', experiment='p5', outputs={wc_session.PLAIN: base['plain']},
                  diagnostics={'facility': base['plain_diagnostics']})
        site_receipt, p5_receipt = {'sha': 'p17-row'}, {'sha': 'p5-row'}
        site_values = np.r_[base['original_values'], -.25][None, :]
        p5_values = np.zeros((1, len(wc_plan.ALL) + len(wc_session.P5_ARMS)))
        p5_column = len(wc_plan.ALL) + wc_session.P5_ARMS.index(wc_session.PLAIN)
        p5_values[0, p5_column] = base['plain']['s']
        parents = wc_session.Parents('p17', 'p5', 'base', None)
        parents.site = SimpleNamespace(get=lambda *args: base)
        key = sample['id']
        parents.elected['smoke', sample['source']] = (
            {key: site_receipt}, {key: p5_receipt}, {key: 0}, site_values, p5_values)
        def raw(record):
            return site if record == site_receipt else p5
        with (patch.object(wc_session, 'read_row', side_effect=raw),
              patch.object(wc_plan.site_plan, 'ARMS', ('site-readout',))):
            joined = parents.get(sample, 'smoke', None)
            self.assertEqual(joined['bindings']['p17']['sha256'], 'p17-row')
            self.assertEqual(joined['bindings']['signal_sha256'], digest(baseline['signal']))
            self.assertEqual(joined['bindings']['ap_sha256'], digest(baseline['ap']))
            self.assertEqual(joined['ap'].tobytes(), base['ap'].tobytes())
            self.assertEqual(joined['signal'].tobytes(), base['signal'].tobytes())
            p5_values[0, p5_column] = -.5
            with self.assertRaisesRegex(ValueError, 'plain score'):
                parents.get(sample, 'smoke', None)
            p5_values[0, p5_column] = base['plain']['s']
            site['baseline'] = dict(baseline, ap=wc_session.packet(base['ap'][::-1]))
            with self.assertRaisesRegex(ValueError, 'baseline'):
                parents.get(sample, 'smoke', None)

    def test_phase_inventories_follow_route_arms(self):
        router = SimpleNamespace(ARMS=('mock-pure', 'mock-weighted'))
        with patch.object(wc_plan, 'selector', return_value=router):
            self.assertEqual(wc_plan.columns('normal'), router.ARMS)
            self.assertEqual(wc_plan.columns('cal'), wc_plan.ALL + router.ARMS)

    def test_repeated_submit_follows_forward_queue_transitions(self):
        queue = SimpleNamespace(P=Path('pending'), ACTIVE=Path('active'), DONE=Path('completed'),
                                enqueue=Mock(return_value=True))
        key, job = 'coverage.json', {'sample': 1}
        item = {'job': job, 'fingerprint': digest(job)}
        with (patch.object(wc_process, 'fleet', queue),
              patch.object(wc_process, 'load', side_effect=[FileNotFoundError, FileNotFoundError, item])
              as read):
            self.assertFalse(wc_process.enqueue_job(key, job))
        self.assertEqual([call.args[0].parent for call in read.call_args_list],
                         [queue.P, queue.ACTIVE, queue.DONE])
        queue.enqueue.assert_not_called()

    def test_signature_cache_detects_same_size_replacement(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as directory:
            first = Path(directory) / 'record'
            other = Path(directory) / 'replacement'
            first.write_text('{"a":1}')
            before = wc_plan.file_hash(first)
            self.assertEqual(wc_plan.read(first), {'a': 1})
            other.write_text('{"a":2}')
            other.replace(first)
            self.assertEqual(wc_plan.read(first), {'a': 2})
            self.assertNotEqual(wc_plan.file_hash(first), before)


class ReleaseTest(unittest.TestCase):
    def test_all_nine_predecessor_phases_and_drained_watcher(self):
        import fcntl
        import site_plan

        with tempfile.TemporaryDirectory(dir='/tmp') as directory:
            root = Path(directory)
            control = root / 'control'
            slots = root / 'predecessor'
            control.mkdir()
            slots.mkdir()
            pending, active = slots / 'pending', slots / 'active'
            pending.mkdir()
            active.mkdir()
            watcher_lock = slots / 'scheduler.lock'
            watcher_lock.touch()
            root_lock = root / 'protocol.json'
            spec = {'scope': 'P17'}
            root_lock.write_text(json.dumps(dict(spec=spec, stamp=digest(spec))))
            (control / 'stop').touch()
            predecessor = SimpleNamespace(F=slots, CONTROL=control, P=pending, ACTIVE=active)
            def run_dir(tag):
                return root / tag
            with (patch.object(wc_fleet, 'R', root),
                  patch.object(wc_fleet, 'predecessor', predecessor),
                  patch.object(wc_fleet, 'unresolved', return_value=False),
                  patch.object(wc_fleet, 'released', return_value={'slot': {'rc': 0}}),
                  patch.object(wc_fleet, 'run_dir', side_effect=run_dir),
                  patch.object(site_plan, 'LOCK', root_lock),
                  patch.object(site_plan, 'identities', return_value=[({}, None)])):
                self.assertIsNone(wc_fleet.predecessor_release())
                for phase, ds in site_plan.PHASES:
                    tag = site_plan.tag(phase, ds)
                    (control / (tag + '-id')).touch()
                    folder = run_dir(tag)
                    folder.mkdir()
                    mark = folder / 'accepted.json'
                    arms = site_plan.ARMS if phase == 'normal' else site_plan.SCORED
                    mark.write_text(json.dumps(dict(run=folder.name, phase=phase, dataset=ds, images=1,
                                                    experiment=digest(spec), arms=arms)))
                    mark.chmod(0o400)
                with watcher_lock.open('r') as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    self.assertIsNone(wc_fleet.predecessor_release())
                self.assertEqual(len(wc_fleet.predecessor_release()['phases']), 9)
                (active / 'unreleased.json').touch()
                self.assertIsNone(wc_fleet.predecessor_release())


if __name__ == '__main__':
    unittest.main()
