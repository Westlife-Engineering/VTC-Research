"""Test the P58 index and replay a bounded sample from signed P53 evidence."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import os
import unittest
from unittest.mock import patch

import numpy as np

import lk_grid as u
import lk_index as ix
import lk_points as points
import lk_replay as replay


def coordinates(level, line, state):
    return dict(u=np.asarray(level, np.uint16), line=np.asarray(line, np.uint8),
                state=np.asarray(state, np.uint16))


class LinkedConcentrationIndexTest(unittest.TestCase):
    def test_reopen_all_complete_scores_at_axis_ends_and_exact_fp64(self):
        keys = ix.RISK
        jobs = [(key, 0, u.WIDTH) for key in keys]
        axis = np.r_[np.linspace(0., 1., u.STATE_COUNT - 1), np.inf]
        axes = dict.fromkeys(keys, axis)
        rows = {keys[0]: coordinates([0] * 6, [0, 0, 1, 107, 107, 107],
                                     [0, 3, 13, 7, 13, u.STATE_COUNT - 1])}
        rng = np.random.default_rng(54)
        values = rng.choice([0., -0., .5, np.nextafter(.5, 1.), 1.], (20, len(ix.COLUMNS)))
        seq = np.arange(len(values))[::-1]
        risks = rng.choice(axis[:-1], (len(keys), len(seq)))
        masks = np.ones((len(seq), 1), bool)
        dataset = ix.DS[0]
        cal = SimpleNamespace(sha256='cal')
        test = SimpleNamespace(sha256='test', products=['toy'])

        def product():
            return ix.fold.Product('toy', seq, 5, values, ix.fold.canonical(values), None, [], [], {})

        with TemporaryDirectory(prefix='lk-index-unit-', dir=ix.R / 'tmp') as folder:
            scratch = Path(folder)
            (scratch / 'tmp').mkdir()
            base, path = scratch / 'scan', scratch / 'index'
            grid = base, {'counts': {ix.TARGET: 6}}, axes

            def allocate(tag, parents, **scope):
                self.assertEqual((tag, parents, scope['dataset']), (ix.tag(dataset), [base.name], dataset))
                path.mkdir()
                (path / 'config.json').write_text('{}')
                return path

            scan = SimpleNamespace(open_grid=lambda: grid, tasks=lambda: jobs,
                                   read=lambda _, job, fields: {key: rows[job[0]][key] for key in fields})
            positions = ix.bind(ix.positions, dict(ix.positions.__globals__, scan=scan))
            with patch.dict(ix.build.__globals__, dict(scan=scan, R=scratch, allocate=allocate,
                            run_dir=lambda _: path, check=lambda grid=None: 'scratch', positions=positions,
                            library=lambda *_: (cal, test, [], (product(),), risks, masks))):
                ix.build(dataset, False)
                ix.build(dataset, True)
                report, arrays = ix.read_index(dataset)
            np.testing.assert_array_equal(arrays['offsets'], [0, 6])
            book = arrays['code00']
            occupied = arrays['index'][0, len(ix.REF):]
            np.testing.assert_array_equal(occupied[arrays['owners'][arrays['slots']]], occupied)
            self.assertEqual(report['distinct'], len(np.unique(occupied)))
            expected = []
            for key in keys:
                for line, state in zip(rows[key]['line'], rows[key]['state'], strict=True):
                    low, upper, _ = ix.ACTIONS[line]
                    arm = np.where(risks[ix.RISK_ID[key], seq] < axis[state], low, upper)
                    expected.append(values[np.arange(len(seq)), arm])
            np.testing.assert_array_equal(product().recover(book[occupied]).T.view(np.uint64),
                                          np.asarray(expected).view(np.uint64))
            np.testing.assert_array_equal(product().recover(book[arrays['static'][0]]).view(np.uint64),
                                          values[:, ix.STATIC_COLUMNS].view(np.uint64))
            rows[keys[-1]]['u'][-1] = 1
            with self.assertRaisesRegex(ValueError, 'point bounds'):
                positions(grid, jobs, 6)
            rows[keys[0]] = coordinates([0] * 6, [0, 0, 1, 107, 107, 1], [0, 3, 13, 7, 13, 14])
            with self.assertRaisesRegex(ValueError, 'point order'):
                positions(grid, jobs, 6)

    def test_native_replay_uses_every_complete_position_and_omission(self):
        dataset = ix.DS[0]
        jobs = [(key, 0, u.WIDTH) for key in ('left', 'empty', 'right')]
        size = len(ix.REF) + 5
        rng = np.random.default_rng(541)
        tables = tuple(rng.integers(0, 8, (size, len(points.point.DETAIL))).astype(np.float64)
                       for _ in range(3))
        index = np.broadcast_to(np.arange(size, dtype=np.uint32), (len(tables), size))
        offsets = np.asarray([0, 2, 2, 5], np.int64)
        den = u.h.hf.DEN[dataset]
        reference, controls = points.point.refs(tables, index, den, True)
        native = {}
        for job, first, stop in zip(jobs, offsets[:-1], offsets[1:], strict=True):
            columns = index[:, len(ix.REF) + first:len(ix.REF) + stop]
            raw = np.stack([table[row] for table, row in zip(tables, columns, strict=True)])
            summary = ix.draw.point_summary(raw, den)
            native[job[0]] = {dataset + '_counts': summary[:, :7], dataset + '_rank': summary[:, 7:],
                              dataset + '_minimum': ix.draw.minimum(raw, controls)}
        scan = SimpleNamespace(tasks=lambda: jobs, name=ix.scan.name,
                               read=lambda _, job, fields: {key: native[job[0]][key] for key in fields})
        verify = ix.bind(points.verify_points, dict(points.verify_points.__globals__, scan=scan))
        grid = Path('.'), {'counts': {ix.TARGET: 5}}, {}
        observed, error = verify(dataset, tables, dict(index=index, offsets=offsets), grid)
        np.testing.assert_array_equal(observed, reference)
        np.testing.assert_array_equal(error, np.zeros(16))
        native[jobs[-1][0]][dataset + '_minimum'][2, 1] += 1
        with self.assertRaisesRegex(ValueError, 'omission mismatch'):
            verify(dataset, tables, dict(index=index, offsets=offsets), grid)

    def test_overlap_preserves_repeated_p58_and_p53_coordinates(self):
        key = ix.RISK[0]
        other = replay.old_index.RISK[0]
        axis = np.r_[np.arange(u.STATE_COUNT - 1, dtype=np.float64), np.inf]
        now = coordinates([0, 0], [1, 107], [0, 3])
        old = coordinates([2, 2], [14, 15], [10, 10])
        jobs = [(key, 0, u.WIDTH)]
        old_jobs = [(other, 0, replay.old_index.u.WIDTH)]
        matches = [replay.probe.Overlap(107, 3., other, 2, 14, 10),
                   replay.probe.Overlap(107, 3., other, 2, 15, 10),
                   replay.probe.Overlap(107, 4., other, 2, 15, 11)]
        historical = dict(offsets=np.array([0, 2], np.int64), slots=np.array([0, 1], np.uint32))
        offsets = np.array([0, 2], np.int64)
        grid = Path('.'), {'counts': {ix.TARGET: 2}}, {key: axis}
        with (patch.object(replay.probe, 'overlaps', return_value=matches),
              patch.multiple(ix.scan, tasks=lambda: jobs, read=lambda *_: now),
              patch.multiple(replay.old_index.scan, tasks=lambda: old_jobs, read=lambda *_: old)):
            a, b, cases, gates = replay.history_mapping(grid, offsets, None, historical)
            np.testing.assert_array_equal(a, [1, 1])
            np.testing.assert_array_equal(b, [0, 1])
            self.assertEqual((len(cases), gates), (2, 3))
            for old_state, new_state in [(10, 4), (11, 3)]:
                old['state'][1], now['state'][1] = old_state, new_state
                with self.assertRaisesRegex(ValueError, 'complete support'):
                    replay.history_mapping(grid, offsets, None, historical)

    def test_each_joint_field_and_private_worker_binding(self):
        self.assertIsNot(replay.boot, replay.previous.boot)
        self.assertIsNot(replay.boot.alerts, replay.previous.boot.alerts)
        self.assertIsNot(replay.joint, replay.previous.joint)
        self.assertIs(replay.joint.boot, replay.boot)
        self.assertTrue(replay.boot._compact_draws_installed)
        self.assertFalse(getattr(replay.previous.boot, '_compact_draws_installed', False))
        self.assertIs(replay.boot.alerts.g, ix)
        values = dict(counts=np.zeros((2, 8), dtype=np.int16), against=np.zeros((2, 24), dtype=np.int16),
                      mask=np.zeros((2, 250), dtype=np.uint8))
        for key in replay.FIELDS:
            wrong = values[key].copy()
            wrong[-1, -1] = 1
            with self.assertRaisesRegex(ValueError, 'paired overlap ' + key):
                replay.same_joint(values, {**values, key: wrong}, 'fixture')


def sample_overlap(dataset, older, old, axis):
    """Take up to two signed complete coordinates per policy kind."""
    rows = []
    offsets = dict(zip((job[0] for job in replay.old_index.scan.tasks()), old['offsets']))
    fields = replay.native_fields(dataset)
    taken = dict.fromkeys(u.KINDS, 0)
    signal = None
    for item in replay.probe.overlaps(ix.RISK[0]):
        kind = u.DIRECTIONS[item.line][2]
        if taken[kind] == 2:
            continue
        if item.signal != signal:
            signal = item.signal
            job = signal, 0, replay.old_index.u.WIDTH
            row = replay.old_index.scan.read(older, job, (*replay.COORDINATES, *fields))
        at = replay.point_at(row, item.old_mask, item.old_line, item.old_state)
        if at is not None:
            native = {name: row[name][at] for name in fields}
            state = replay.probe.state_at(axis, item.cut)
            rows.append((item.line, state, int(offsets[signal]) + at, native))
            taken[kind] += 1
    ix.require(all(taken.values()), f'P58 smoke needs a complete position per kind {taken}')
    return sorted(rows, key=lambda x: x[:2])


def real(dataset):
    """Rebuild limited P58 FP64 and 2,000-draw outputs against signed P53 locations."""
    ix.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU only')
    ix.install()
    older = u.histories()
    data = u.prepare(older)
    axis, _, _ = u.rd.grid(data.risk, 0)
    axes = dict.fromkeys(ix.RISK, axis)
    for phase in ('cal', 'test'):
        suffix = f'{phase}-{dataset}'
        axes[f'masks-{suffix}'] = data.masks[phase, dataset]
        for risk, values in zip(ix.RISK, data.risk[phase, dataset], strict=True):
            axes[f'{risk}-{suffix}'] = values
    old_record, _ = replay.old_index.read_index(dataset, ())
    names = tuple(f'code{i:02d}' for i in range(len(old_record['categories'])))
    old_record, old = replay.old_index.read_index(dataset, ('index', 'offsets', 'slots', 'static', *names))
    before = replay.score_alignment(old_record, replay.old_index.library(dataset, older, signals=False), dataset)
    rows = sample_overlap(dataset, older, old, axis)
    source = older[0], older[1], u.load(older[0] / 'inputs.json')
    library = ix.bind(ix.library, dict(ix.library.__globals__, scan_receipt=lambda _: source))
    _, _, _, parts, risks, masks = library(dataset, older[:2] + (axes,))
    coord = coordinates(np.zeros(len(rows)), [row[0] for row in rows], [row[1] for row in rows])
    groups = [(0, axis, slice(0, len(rows)))]
    index = np.empty((len(parts), len(ix.REF) + len(rows)), dtype=np.uint32)
    codes, static = [], []
    for part, out in zip(parts, index, strict=True):
        constant, _ = ix.index_product(part, risks, masks, groups, coord, out)
        static.append(constant)
        codes.append(part.codes())
    static = np.stack(static)
    now = dict(index=index, static=static, **dict(zip(names, codes, strict=True)))
    a = np.arange(len(rows), dtype=np.uint32)
    b = np.asarray([row[2] for row in rows], dtype=np.uint32)
    replay.compare_books(now, old, parts, before, a, b, 'P58 smoke')
    replay.compare_static(now, old, parts, before, dataset)
    with TemporaryDirectory(prefix='lk-index-smoke-', dir=ix.R / 'tmp') as folder:
        scratch = Path(folder)
        tools = SimpleNamespace(HERE=ix.P33, ROOT=scratch, hashfile=ix.hashfile, require=ix.require,
                                digest=ix.digest, draw=ix.draw)
        with (patch.object(replay.boot.alerts, 'g', tools), patch.object(replay.joint, 'g', tools),
              patch.object(replay.joint, 'ROOT', scratch), patch.object(points.point, 'SCRATCH', scratch),
              patch.dict(os.environ, TMPDIR=str(scratch))):
            alerts, precision = replay.boot.alerts, replay.boot.precision
            alerts.prepare()
            replay.joint.prepare()
            den = u.h.hf.DEN[dataset]
            point_tables = tuple(np.empty((len(code), len(points.point.DETAIL))) for code in codes)
            points.point.fill(dataset, parts, codes, point_tables, 2, False)
            _, controls = points.point.refs(point_tables, index, den, dataset != u.K)
            native = [np.stack([row[3][field] for row in rows]) for field in replay.native_fields(dataset)]
            candidates = index[:, len(ix.REF):]
            delta = points.point.verify_cell(point_tables, candidates, den, controls,
                                             *native[:2], native[2] if len(native) == 3 else None, dataset)
            states = ix.draw.state_order(parts)
            weights = [alerts.weights(part, state) for part, state in zip(parts, states, strict=True)]
            tables = [[precision.compute(part, code, w[1]) if dataset == u.K else alerts.compute(part, code, w)]
                      for part, code, w in zip(parts, codes, weights, strict=True)]
            den = np.stack([w[3] for w in weights])
            frozen = ix.draw.reference(dataset, ix.REF)
            controls = replay.joint.gather(tables, index[:, :len(ix.REF)], den)
            for vector, k in zip(controls, (4,) if dataset == u.K else (0, 1, 3), strict=True):
                np.testing.assert_array_equal(vector, frozen[k].T)
            six = replay.joint.gather(tables, static, den)
            ix.require(all(x.shape == (len(ix.STATIC), ix.draw.DRAWS) for x in six), 'P58 six static draws')
            joint = replay.joint.evaluate(candidates, replay.joint.expand_ptr(tables),
                                          den, replay.joint.reference(controls))
    signed = replay.JointEvidence(dataset, replay.old_index.u.TAG, replay.old_index.tag(dataset), old_record)
    replay.same_joint(joint, signed.read(old['slots'][b]), 'P58 P53 smoke')
    print('P58 P53 smoke', dataset, 'positions', len(rows), 'max native delta', float(max(delta)),
          'paired draws', ix.draw.REPS, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--prior', choices=ix.DS)
    args = parser.parse_args()
    if args.prior:
        real(args.prior)
    else:
        unittest.main(argv=[__file__], verbosity=2)
