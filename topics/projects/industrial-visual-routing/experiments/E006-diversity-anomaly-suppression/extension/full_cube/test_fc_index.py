"""Synthetic and prior-receipt checks for P40 without creating production evidence."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import os
import unittest

import numpy as np

import fc_index as ix
import fc_points as points
import fc_replay as replay


def row(raw, bits, complete):
    return {name: np.asarray(v, dtype)
            for name, v, dtype in (('raw', raw, np.uint32), ('conditions', bits, np.uint16),
                                   ('full', complete, np.uint32))}


def read_from(rows):
    return lambda _, gate, fields: {k: rows[gate][k] for k in fields}


def toy(values):
    n = len(values)
    books, reps = ix.compact(values)
    return ix.fold.Product('toy', np.arange(n), 2, books, reps, np.array([0, 1, 2]),
                           ['n0', 'n1'], ['a0', 'a1', 'a2'], {})


class CubeIndexTest(unittest.TestCase):
    def test_complete_positions_preserve_empty_gates_and_global_uint64_order(self):
        gates = [row([], [], []) for _ in range(ix.GATE_COUNT)]
        gates[0] = row([1, 2, 3], [1, 129, 385], [2, 3])
        gates[-1] = row([ix.CUBE - 1], [ix.FULL_BIT], [ix.CUBE - 1])
        grid = (Path('.'), {'stats': {ix.TARGET: 3}})
        actual = ix.positions(grid, read_from(gates))
        np.testing.assert_array_equal(actual['offsets'][:3], [0, 2, 2])
        np.testing.assert_array_equal(actual['offsets'][-3:], [2, 2, 3])
        np.testing.assert_array_equal(actual['conditions'], [129, 385, 128])
        np.testing.assert_array_equal(actual['full'], [2, 3, ix.CUBE - 1])
        self.assertEqual(actual['nominal'].dtype, np.uint64)
        self.assertEqual(actual['nominal'][-1], 5709862223)
        gates[-1]['full'][0] = 0
        with self.assertRaisesRegex(ValueError, 'complete position order'):
            ix.positions(grid, read_from(gates))
        gates[0]['raw'][1] = 0
        with self.assertRaisesRegex(ValueError, 'raw position order'):
            ix.positions(grid, read_from(gates))

    def test_codebook_preserves_neighbors_signed_zero_and_duplicate_slots(self):
        next_value = np.nextafter(.5, 1.)
        values = np.tile(np.array([-.0, .0, .5, next_value, .5]), (5, 1))
        source = SimpleNamespace(scores=values)
        part = toy(values)
        group = np.array([0, 2, 0, 1, 2], dtype=np.uint8)
        part.seq = np.array([1, 0, 4, 3, 2])
        triple = np.array([(1, 2, 4), (1, 4, 4), (0, 2, 3), (1, 2, 4)], np.uint16)
        with patch.object(ix.fc_scan, 'grouping', return_value=group):
            ids = ix.register(source, part, 0, ix.DS[0], triple)
        selected = triple[:, group[part.seq]]
        np.testing.assert_array_equal(part.recover(part.codes()[ids]).T.view(np.uint64),
                                      values[part.seq, selected].view(np.uint64))
        self.assertEqual(ids.tolist(), [0, 0, 1, 0])
        owners, slots = ix.surface.reduce_columns(np.vstack((ids, [0, 1, 0, 0])).astype(np.uint32))
        np.testing.assert_array_equal(owners, [0, 1, 2])
        np.testing.assert_array_equal(slots, [0, 1, 2, 0])

    def test_wide_library_splits_to_exact_uint8_native_batches(self):
        values = np.stack([np.arange(len(ix.COLUMNS), dtype=np.float64) + j / 8 for j in range(5)])
        values[0, :2] = [-0., 0.]
        part = toy(values)
        code = part.reps.copy()
        self.assertEqual(code.dtype, np.uint16)
        batches = list(ix.narrow(part, code))
        self.assertGreater(len(batches), 1)
        for span, local, reduced in batches:
            self.assertEqual(reduced.dtype, np.uint8)
            self.assertLessEqual(local.values.shape[1], 256)
            np.testing.assert_array_equal(local.recover(reduced).view(np.uint64),
                                          part.recover(code[span]).view(np.uint64))

    def test_all_native_metrics_and_omission_margins_are_checked(self):
        d = ix.DS[0]
        rng = np.random.default_rng(40)
        n = ix.NREF + 4
        tables = tuple(rng.integers(0, 8, (n, len(points.point.DETAIL))).astype(np.float64)
                       for _ in range(3))
        index = np.broadcast_to(np.arange(n, dtype=np.uint32), (len(tables), n))
        offsets = np.array([0, 1, 1, 4], np.int64)
        full = np.array([88, 0, 2, 440], np.uint32)
        grid = (Path('.'), {'stats': {ix.TARGET: 4}})
        den = points.h.hf.DEN[d]
        refs, controls = points.point.refs(tables, index, den, True)
        native = []
        for a, b in zip(offsets[:-1], offsets[1:], strict=True):
            block = index[:, ix.NREF + a:ix.NREF + b]
            packed = np.stack([table[c] for table, c in zip(tables, block, strict=True)])
            summary = ix.draw.point_summary(packed, den)
            native.append(dict(full=full[a:b], **{d + '_counts': summary[:, :7],
                d + '_rank': summary[:, 7:], d + '_minimum': ix.draw.minimum(packed, controls)}))
        where = dict(index=index, offsets=offsets, full=full)
        original, max_delta = points.verify_points(d, tables, where, grid, read_from(native))
        np.testing.assert_array_equal(original, refs)
        np.testing.assert_array_equal(max_delta, np.zeros(16))
        native[-1][d + '_minimum'][-1, 1] += 1
        with self.assertRaisesRegex(ValueError, 'omission mismatch'):
            points.verify_points(d, tables, where, grid, read_from(native))

    def test_reuse_keeps_product_and_joint_worker_state_private(self):
        import te_bootstrap
        import te_joint
        self.assertIsNot(replay.boot, te_bootstrap)
        self.assertIsNot(replay.joint, te_joint)
        self.assertIsNot(replay.boot.alerts, te_bootstrap.alerts)
        self.assertIs(replay.joint.boot, replay.boot)
        self.assertEqual((ix.draw.REPS, ix.draw.DRAWS, len(ix.draw.FIELDS)), (2000, 2001, 8))


def compare_true(d, data, gates, prepared):
    _, _, _, parts = ix.library(d, data)
    old = replay.historical(d, gates)
    expected = {k: [] for k in replay.OUTPUTS}
    chosen = {}
    for gate in gates:
        full, recorded = old[gate]
        if len(full):
            probes = np.unique(np.linspace(0, len(full) - 1, min(len(full), 4), dtype=np.int64))
            chosen[gate] = full[probes]
            for k in expected:
                expected[k].append(recorded[k][probes])
    ix.require(any(g < 72 for g in chosen) and any(g >= 72 for g in chosen), 'both historical CP witnesses')
    gates = list(chosen)
    offsets = np.r_[0, np.cumsum([len(chosen[g]) for g in gates])]
    index = np.empty((len(parts), ix.NREF + offsets[-1]), np.uint32)
    native = {}
    for gate_i, gate in enumerate(gates):
        a, b = offsets[gate_i:gate_i + 2]
        triples = ix.fc_scan.coordinates(chosen[gate])
        for j, (source, part) in enumerate(zip(data.products[d], parts, strict=True)):
            index[j, :ix.NREF] = [part.register(row) for row in part.reps[len(ix.ARMS):]]
            index[j, ix.NREF + a:ix.NREF + b] = ix.register(source, part, gate, d, triples)
        groups = {k: [ix.fc_scan.grouping(p, k, gate) for p in data.products[k]] for k in ix.DS}
        current = ix.fc_scan.raw_summary(data, groups, prepared, triples)
        native[gate_i] = dict(full=chosen[gate], **{d + '_counts': current[d][:, :7],
                             d + '_rank': current[d][:, 7:]})
        if d != points.h.K:
            native[gate_i][d + '_minimum'] = current[d + '_minimum']
    codes = [p.codes() for p in parts]
    tables = tuple(np.empty((len(c), len(points.point.DETAIL))) for c in codes)
    points.fill(d, parts, codes, tables, 2, False)
    where = dict(index=index, offsets=offsets, full=np.concatenate(list(chosen.values())))
    grid = (Path('.'), {'stats': {ix.TARGET: len(where['full'])}})
    _, errors = points.verify_points(d, tables, where, grid, read_from(native),
                                    data.static[d][len(ix.ARMS):])
    states = ix.draw.state_order(parts)
    weights = [replay.boot.alerts.weights(part, state) for part, state in zip(parts, states, strict=True)]
    records = []
    for part, code, w, state in zip(parts, codes, weights, states, strict=True):
        current = (replay.boot.precision.compute(part, code, w[1]) if d == points.h.K
                   else replay.boot.alerts.compute(part, code, w))
        ids = np.unique([0, len(code) // 2, len(code) - 1])
        baseline = ix.draw.estimates(part, code[ids], state, d == points.h.K)
        if d == points.h.K:
            np.testing.assert_array_equal(current[ids].view(np.uint64), baseline['rank'].view(np.uint64))
        else:
            tp, fp, auc = replay.boot.alerts.expand(current[ids], w)
            np.testing.assert_array_equal(tp, baseline['alarms'][:, :, 0])
            np.testing.assert_array_equal(fp, baseline['alarms'][:, :, 1])
            np.testing.assert_array_equal(auc.view(np.uint64), baseline['rank'].view(np.uint64))
        records.append([current])
    den = np.stack([w[3] for w in weights])
    controls = replay.joint.gather(records, index[:, :ix.NREF], den)
    original = ix.draw.reference(d, ix.REF)
    for got, j in zip(controls, ([4] if d == points.h.K else [0, 1, 3]), strict=True):
        np.testing.assert_array_equal(got, original[j].T)
    coords = index[:, ix.NREF:]
    obs = replay.joint.evaluate(coords, replay.joint.expand_ptr(records), den, replay.joint.reference(controls))
    independent = ix.draw.compare_all(replay.joint.gather(records, coords, den), controls, ix.REF)
    for k, table in zip(replay.OUTPUTS, independent, strict=True):
        np.testing.assert_array_equal(obs[k], table)
        np.testing.assert_array_equal(obs[k], np.concatenate(expected[k]))
    print('signed input smoke', d, 'gates', gates, 'positions', len(where['full']),
          'max point difference', max(errors), 'draws', ix.draw.REPS, flush=True)


def real(gates):
    ix.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU-only E006 runtime')
    ix.install()
    data = ix.inputs()
    prepared = ix.fc_scan.prepare(data)
    with TemporaryDirectory(prefix='fc-replay-smoke-', dir=ix.R / 'tmp') as folder:
        scratch = Path(folder)
        alerts = SimpleNamespace(ROOT=scratch, hashfile=ix.hashfile, require=ix.require, digest=ix.digest,
                                 draw=ix.draw)
        joint = SimpleNamespace(ROOT=scratch, HERE=ix.P33)
        with (patch.object(replay.boot.alerts, 'g', alerts), patch.object(replay.joint, 'g', joint),
              patch.object(replay.joint, 'ROOT', scratch), patch.object(points.point, 'SCRATCH', scratch),
              patch.object(ix.fc_scan.native, 'R', scratch), patch.dict(os.environ, TMPDIR=str(scratch))):
            replay.boot.alerts.prepare()
            replay.joint.prepare()
            for d in ix.DS:
                compare_true(d, data, gates, prepared)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--real', nargs='*', type=int)
    args = cli.parse_args()
    if args.real is None:
        unittest.main(argv=[__file__], verbosity=2)
    else:
        real(args.real or [37, 86, 102, 125, 126])
