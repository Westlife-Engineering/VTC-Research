"""Test the P59 index and replay a bounded sample from signed P55 and P56 evidence."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import os
import unittest
from unittest.mock import patch

import numpy as np

import ck_grid as u
import ck_index as ix
import ck_points as points
import ck_replay as replay


def coordinates(level, line, state):
    return dict(u=np.asarray(level, np.uint16), line=np.asarray(line, np.uint8),
                state=np.asarray(state, np.uint16))


class ConditionalPrefixIndexTest(unittest.TestCase):
    def test_reopen_all_complete_scores_with_empty_axis_and_exact_fp64(self):
        keys = ix.RISK
        jobs = [(key, 0, u.WIDTH) for key in keys]
        axes = dict.fromkeys(keys, u.AXIS)
        rows = {key: coordinates([], [], []) for key in keys}
        rows[keys[0]] = coordinates([0] * 4, [0, 0, 1, 71], [0, 3, 13, 14])
        rows[keys[-1]] = coordinates([0, 0], [0, 71], [7, 13])
        rng = np.random.default_rng(54)
        values = rng.choice([0., -0., .5, np.nextafter(.5, 1.), 1.], (20, len(ix.COLUMNS)))
        seq = np.arange(len(values))[::-1]
        risks = rng.choice(u.AXIS[:-1], (len(keys), len(seq)))
        masks = np.ones((len(seq), 1), bool)
        dataset = ix.DS[0]
        cal = SimpleNamespace(sha256='cal')
        test = SimpleNamespace(sha256='test', products=['toy'])

        def product():
            return ix.fold.Product('toy', seq, 5, values, ix.fold.canonical(values), None, [], [], {})

        with TemporaryDirectory(prefix='ck-index-unit-', dir=ix.R / 'tmp') as folder:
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
            np.testing.assert_array_equal(arrays['offsets'], [0, *([4] * (len(keys) - 1)), 6])
            book = arrays['code00']
            occupied = arrays['index'][0, len(ix.REF):]
            np.testing.assert_array_equal(occupied[arrays['owners'][arrays['slots']]], occupied)
            self.assertEqual(report['distinct'], len(np.unique(occupied)))
            expected = []
            for key in keys:
                for line, state in zip(rows[key]['line'], rows[key]['state'], strict=True):
                    low, upper, _ = ix.ACTIONS[line]
                    arm = np.where(risks[ix.RISK_ID[key], seq] < u.AXIS[state], low, upper)
                    expected.append(values[np.arange(len(seq)), arm])
            np.testing.assert_array_equal(product().recover(book[occupied]).T.view(np.uint64),
                                          np.asarray(expected).view(np.uint64))
            np.testing.assert_array_equal(product().recover(book[arrays['static'][0]]).view(np.uint64),
                                          values[:, ix.STATIC_COLUMNS].view(np.uint64))
            rows[keys[-1]]['u'][-1] = 1
            with self.assertRaisesRegex(ValueError, 'point bounds'):
                positions(grid, jobs, 6)
            rows[keys[-1]] = coordinates([0, 0], [71, 0], [13, 7])
            with self.assertRaisesRegex(ValueError, 'point order'):
                positions(grid, jobs, 6)

    def test_native_replay_uses_every_complete_position_and_omission(self):
        dataset = ix.DS[0]
        jobs = [(key, 0, u.WIDTH) for key in ix.RISK[:3]]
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

    def test_overlap_preserves_duplicate_historical_points_and_checks_support(self):
        key, next_key = ix.RISK[:2]
        other = 'TM0177'
        now = {key: coordinates([0, 0], [1, 71], [0, 3]), next_key: coordinates([0], [4], [3])}
        old = coordinates([2, 2], [14, 15], [1, 1])
        jobs = [(risk, 0, u.WIDTH) for risk in (key, next_key)]
        old_jobs = [(other, 0, 8)]
        gate = replay.probe.Gate
        matches = {key: [gate(71, 3, other, 2, 14, 1.30), gate(71, 3, other, 2, 15, 1.30),
                         gate(71, 4, other, 2, 15, 1.32)],
                   next_key: [gate(4, 3, other, 2, 14, 1.30)]}
        historical = dict(offsets=np.array([0, 2], np.int64), slots=np.array([0, 1], np.uint32))
        offsets = np.array([0, 2, 3], np.int64)
        grid = Path('.'), {'counts': {ix.TARGET: 3}}, {}
        older = Path('.'), {}, {other: np.array([1.29, 1.31, 1.33])}
        index = SimpleNamespace(RISK=(other,), u=SimpleNamespace(WIDTH=8), ACTIONS=np.zeros((32, 3)),
                                scan=SimpleNamespace(tasks=lambda: old_jobs, read=lambda *_: old))
        with (patch.object(replay.probe, 'overlaps', side_effect=lambda risk: {'P56': matches[risk]}),
              patch.multiple(ix.scan, tasks=lambda: jobs, read=lambda _, job, __: now[job[0]]),
              patch.object(ix, 'RISK', (key, next_key)), patch.dict(replay.HISTORIES, {'P56': index})):
            a, b, cases, gates = replay.history_mapping('P56', grid, offsets, older, historical)
            np.testing.assert_array_equal(a, [1, 1, 2])
            np.testing.assert_array_equal(b, [0, 1, 0])
            self.assertEqual((len(cases), gates), (3, 4))
            now[key]['state'][1] = 4
            with self.assertRaisesRegex(ValueError, 'complete support'):
                replay.history_mapping('P56', grid, offsets, older, historical)

    def test_each_joint_field_and_private_compact_worker_binding(self):
        self.assertIsNot(replay.boot, replay.previous.boot)
        self.assertIsNot(replay.boot.alerts, replay.previous.boot.alerts)
        self.assertIsNot(replay.joint, replay.previous.joint)
        self.assertIs(replay.joint.boot, replay.boot)
        self.assertIs(replay.boot.alerts.g, ix)
        self.assertTrue(replay.boot._compact_draws_installed)
        values = dict(counts=np.zeros((2, 8), dtype=np.int16), against=np.zeros((2, 24), dtype=np.int16),
                      mask=np.zeros((2, 250), dtype=np.uint8))
        for key in replay.FIELDS:
            wrong = values[key].copy()
            wrong[-1, -1] = 1
            with self.assertRaisesRegex(ValueError, 'paired overlap ' + key):
                replay.same_joint(values, {**values, key: wrong}, 'fixture')

    def test_compact_codec_preserves_exact_paired_layouts(self):
        with TemporaryDirectory(prefix='ck-compact-unit-', dir=ix.R / 'tmp') as folder:
            path = Path(folder)
            floats = np.tile([0., -0., .5, np.nextafter(.5, 1.), 1.], (4, 401))[:, :ix.draw.DRAWS].copy()
            floats[1, -1] = -0.
            integers = (floats.view(np.uint64) >> 32).astype(np.uint32)
            for name, values in (('float', floats), ('integer', integers)):
                tile = path / f'{name}.zst'
                info = replay.compact_draws.write_tile(tile, values)
                actual = replay.compact_draws.read_tile(tile, info, values.shape, values.dtype)
                np.testing.assert_array_equal(actual.view(np.uint8), values.view(np.uint8))
                self.assertFalse(actual.flags.writeable)


def sample_overlap(dataset, source, index, older, old):
    """Take one dynamic gate per available prefix and one fixed gate from each polarity."""
    archive, rows = {}, []
    offsets = dict(zip((job[0] for job in index.scan.tasks()), old['offsets']))
    fields = (*replay.native_fields(dataset), 'drop_fp', 'drop_both')
    candidates = []
    for key in ('K041', 'K096', 'K170'):
        for gate in replay.probe.overlaps(key)[source]:
            if gate.risk not in archive:
                job = gate.risk, 0, index.u.WIDTH
                archive[gate.risk] = index.scan.read(older, job, (*replay.COORDINATES, *fields))
            row = archive[gate.risk]
            state = replay.probe.historical_state(source, gate, older[2])
            at = replay.point_at(row, gate.mask, gate.old_line, state)
            if at is not None:
                native = {name: row[name][at] for name in fields}
                candidates.append((key, gate, int(offsets[gate.risk]) + at, native))
    for select, value in ((lambda gate: gate.state in (0, 14) and gate.line % 2 == 0, None),
                          (lambda gate: gate.state in (0, 14) and gate.line % 2 == 1, None),
                          (lambda gate: gate.state not in (0, 14), 'K041'),
                          (lambda gate: gate.state not in (0, 14), 'K096'),
                          (lambda gate: gate.state not in (0, 14), 'K170')):
        selected = next((r for r in candidates if (value is None or r[0] == value) and select(r[1])), None)
        if selected is not None:
            rows.append(selected)
    ix.require(any(row[1].state not in (0, 14) for row in rows), f'P59 {source} sample has dynamic support')
    return rows


def encode_sample(dataset, prior, data, rows):
    axes = dict.fromkeys(ix.RISK, u.AXIS)
    for phase in ('cal', 'test'):
        suffix = f'{phase}-{dataset}'
        axes[f'masks-{suffix}'] = data.masks[phase, dataset]
        for risk, values in zip(ix.RISK, data.risk[phase, dataset], strict=True):
            axes[f'{risk}-{suffix}'] = values
    source = prior[0], prior[1], u.load(prior[0] / 'inputs.json')
    library = ix.bind(ix.library, dict(ix.library.__globals__, scan_receipt=lambda _: source))
    _, _, _, parts, risks, masks = library(dataset, prior[:2] + (axes,))
    coord = coordinates(np.zeros(len(rows)), [row[1].line for row in rows], [row[1].state for row in rows])
    order = np.asarray([ix.RISK_ID[row[0]] for row in rows])
    groups = [(k, u.AXIS, slice(a, b)) for k, a, b in ix.fold.runs(order)]
    index = np.empty((len(parts), len(ix.REF) + len(rows)), dtype=np.uint32)
    static, codes = [], []
    for part, out in zip(parts, index, strict=True):
        constant, _ = ix.index_product(part, risks, masks, groups, coord, out)
        static.append(constant)
        codes.append(part.codes())
    current = dict(index=index, static=np.stack(static), **{f'code{i:02d}': x for i, x in enumerate(codes)})
    return parts, codes, current


def replay_sample(dataset, parts, codes, current, rows, scratch):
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
        index = current['index']
        _, controls = points.point.refs(point_tables, index, den, dataset != u.K)
        native = [np.stack([row[3][field] for row in rows]) for field in replay.native_fields(dataset)]
        candidates = index[:, len(ix.REF):]
        delta = points.point.verify_cell(point_tables, candidates, den, controls,
                                         *native[:2], native[2] if len(native) == 3 else None, dataset)
        states = ix.draw.state_order(parts)
        weights = [alerts.weights(part, state) for part, state in zip(parts, states, strict=True)]
        tables = []
        for i, (part, code, w) in enumerate(zip(parts, codes, weights, strict=True)):
            raw = precision.compute(part, code, w[1]) if dataset == u.K else alerts.compute(part, code, w)
            file = scratch / f'block{i:02d}.zst'
            proof = replay.compact_draws.write_tile(file, raw)
            tables.append([replay.compact_draws.read_tile(file, proof, raw.shape, raw.dtype)])
        den = np.stack([w[3] for w in weights])
        frozen = ix.draw.reference(dataset, ix.REF)
        controls = replay.joint.gather(tables, index[:, :len(ix.REF)], den)
        for vector, k in zip(controls, (4,) if dataset == u.K else (0, 1, 3), strict=True):
            np.testing.assert_array_equal(vector, frozen[k].T)
        six = replay.joint.gather(tables, current['static'], den)
        ix.require(all(x.shape == (len(ix.STATIC), ix.draw.DRAWS) for x in six), 'P59 six static draws')
        joint = replay.joint.evaluate(candidates, replay.joint.expand_ptr(tables),
                                      den, replay.joint.reference(controls))
    return joint, float(max(delta))


def real(dataset):
    """Recompute a small sample of signed P55 and P56 complete positions."""
    ix.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU only')
    ix.install()
    prior = u.histories()
    data = u.prepare(prior)
    grids = replay.probe.signed_grids()
    for source, index in replay.HISTORIES.items():
        older = grids[source]
        record, _ = index.read_index(dataset, ())
        names = tuple(f'code{i:02d}' for i in range(len(record['categories'])))
        record, old = index.read_index(dataset, ('index', 'offsets', 'slots', 'static', *names))
        historical = replay.score_alignment(record, index.library(dataset, older, signals=False), dataset)
        rows = sorted(sample_overlap(dataset, source, index, older, old), key=lambda row: row[0])
        parts, codes, current = encode_sample(dataset, prior, data, rows)
        a = np.arange(len(rows), dtype=np.uint32)
        b = np.asarray([row[2] for row in rows], dtype=np.uint32)
        scope = f'P59 {source} {dataset} smoke'
        replay.compare_books(current, old, parts, historical, a, b, scope)
        replay.compare_static(current, old, parts, historical, scope)
        with TemporaryDirectory(prefix='ck-index-smoke-', dir=ix.R / 'tmp') as folder:
            joint, delta = replay_sample(dataset, parts, codes, current, rows, Path(folder))
        signed = replay.JointEvidence(dataset, index.u.TAG, index.tag(dataset), record)
        replay.same_joint(joint, signed.read(old['slots'][b]), scope)
        print(scope, 'positions', len(rows), 'max native delta', delta, 'paired draws', ix.draw.REPS, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--prior', choices=ix.DS)
    args = parser.parse_args()
    if args.prior:
        real(args.prior)
    else:
        unittest.main(argv=[__file__], verbosity=2)
