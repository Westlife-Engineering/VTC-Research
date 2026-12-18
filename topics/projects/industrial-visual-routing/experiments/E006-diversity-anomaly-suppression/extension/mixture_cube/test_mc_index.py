"""Check the P42 bindings and replay signed P39 inputs in scratch."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import os
import unittest

import numpy as np

import mc_index as ix
import mc_points as points
import mc_replay as replay
import test_fc_index as p40_test


class MixtureCubeTest(unittest.TestCase):
    def test_gate_order_preserves_empty_intervals_and_uint64_nominal_positions(self):
        row = p40_test.row
        gates = [row([], [], []) for _ in range(ix.GATE_COUNT)]
        gates[0] = row([1, 2], [1, 129], [2])
        gates[-1] = row([ix.CUBE - 1], [ix.FULL_BIT], [ix.CUBE - 1])
        grid = (Path('.'), {'stats': {ix.TARGET: 2}})
        actual = ix.positions(grid, p40_test.read_from(gates))
        self.assertEqual(len(actual['offsets']), ix.GATE_COUNT + 1)
        np.testing.assert_array_equal(actual['offsets'][1:-1], np.ones(ix.GATE_COUNT - 1))
        np.testing.assert_array_equal(actual['nominal'], [2, ix.GATE_COUNT * ix.CUBE - 1])
        self.assertEqual(actual['nominal'].dtype, np.uint64)
        gates[-1]['full'][0] = 0
        with self.assertRaisesRegex(ValueError, 'complete position order'):
            ix.positions(grid, p40_test.read_from(gates))

    def test_p39_coordinates_cover_every_direction_in_the_closed_risk_interval(self):
        data = dict(
            risk_cut_offsets=np.asarray([0, 2, 5]),
            risk_cuts=np.asarray([-.5, np.inf, .5, 1., np.inf]),
            offsets=np.asarray([0, 1, 6]),
            loc=np.asarray([[0, 0, 0], [3, 0, 0], [4, 0, 0], [4, 0, 1], [4, 1, 1], [5, 1, 0]],
                           dtype=np.uint16))
        actions = np.asarray([80, 4], dtype=np.uint32)
        flat, old = replay.find_overlap(data, 1, 1, .5, actions, 3)
        np.testing.assert_array_equal(flat, [80])
        np.testing.assert_array_equal(old, [2])
        flat, old = replay.find_overlap(data, 1, 1, np.nextafter(.5, 1.), actions, 3)
        np.testing.assert_array_equal(flat, [4, 80])
        np.testing.assert_array_equal(old, [4, 3])
        flat, old = replay.find_overlap(data, 1, 1, 1.1, actions, 3)
        self.assertEqual(len(flat), len(old))
        self.assertEqual(len(old), 0)

    def test_complete_equality_rejects_missing_and_extra_p39_actions(self):
        cells = np.asarray([1, 2, 4, 80, 83], dtype=np.uint32)
        actions = np.asarray([80, 4, 50], dtype=np.uint32)
        np.testing.assert_array_equal(replay.exact_coverage(cells, actions, [4, 80]), [2, 3])
        with self.assertRaisesRegex(ValueError, 'coverage'):
            replay.exact_coverage(cells, actions, [4])
        with self.assertRaisesRegex(ValueError, 'coverage'):
            replay.exact_coverage(cells, actions, [4, 50, 80])

    def test_private_registry_points_and_replay_are_bound_to_p42(self):
        import fc_index
        import fc_points
        import fc_replay
        d = ix.DS[0]
        values = np.tile(np.asarray([-0., +0., .5, np.nextafter(.5, 1.)]), (5, 1))
        source = SimpleNamespace(scores=values)
        part = p40_test.toy(values)
        triple = np.array([[0, 1, 3], [1, 1, 3], [0, 1, 3]], np.uint16)
        branch = np.array([0, 1, 2, 0, 2], np.uint8)
        with patch.object(ix.mc_scan, 'grouping', return_value=branch) as mocked:
            ids = ix.register(source, part, 2, d, triple)
        mocked.assert_called_once_with(source, d, 2)
        np.testing.assert_array_equal(ids, [0, 1, 0])
        np.testing.assert_array_equal(part.recover(part.codes()[ids]).T.view(np.uint64),
                                      values[np.arange(len(branch)), triple[:, branch]].view(np.uint64))
        self.assertEqual(ix.tag(d), 'mixture-cube-index-' + d)
        self.assertEqual(replay.boot.tag(d), 'mixture-cube-bootstrap-' + d)
        self.assertEqual(replay.joint.tag(d), 'mixture-cube-joint-' + d)
        self.assertIsNot(fc_index.positions.__globals__, ix.positions.__globals__)
        self.assertIsNot(fc_points.point, points.point)
        self.assertIsNot(fc_replay.boot, replay.boot)
        self.assertIsNot(fc_replay.boot.alerts, replay.boot.alerts)
        self.assertIsNot(fc_replay.joint, replay.joint)
        self.assertIs(replay.joint.boot, replay.boot)
        self.assertIs(replay.joint.g.read_index, ix.read_index)


_test = dict(vars(p40_test), ix=ix, points=points, replay=replay)
for _name in ('test_wide_library_splits_to_exact_uint8_native_batches',
              'test_all_native_metrics_and_omission_margins_are_checked'):
    setattr(MixtureCubeTest, _name, ix.bind(getattr(p40_test.CubeIndexTest, _name), _test))


def raw_witness(data, d, gate, flat):
    fields = (d + '_counts', d + '_rank')
    if d != points.h.K:
        fields += (d + '_minimum',)
    _, _, source, (u, state) = ix.mc_scan.overlap(data, gate)
    take = np.flatnonzero((source['u'] == u) & (source['state'] == state))
    actions = ix.mc_scan.positions(ix.mc_scan.PREVIOUS[source['line'][take]])
    order = np.argsort(actions)
    pos = np.searchsorted(actions[order], flat)
    np.testing.assert_array_equal(actions[order][pos], flat)
    return dict(full=flat, **{k: source[k][take[order[pos]]] for k in fields})


def compare_true(d, data, gates, summary):
    _, _, _, parts = ix.library(d, data)
    history = replay.historical(d, gates, summary)
    expected = {k: [] for k in replay.OUTPUTS}
    chosen = {}
    for gate in gates:
        full, recorded = history[gate]
        if len(full):
            probes = np.unique(np.linspace(0, len(full) - 1, min(len(full), 4), dtype=np.int64))
            chosen[gate] = full[probes]
            for key in expected:
                expected[key].append(recorded[key][probes])
    ix.require(bool(chosen), 'P42 smoke contains a complete signed P39 overlap')
    native = [raw_witness(data, d, gate, flat) for gate, flat in chosen.items()]
    offsets = np.r_[0, np.cumsum([len(flat) for flat in chosen.values()])]
    # Preserve absolute P42 gate numbers during full index assembly.
    sizes = np.zeros(ix.GATE_COUNT, np.int64)
    for gate, flat in chosen.items():
        sizes[gate] = len(flat)
    global_where = dict(offsets=np.r_[0, np.cumsum(sizes)],
                        full=np.concatenate([chosen[g] for g in sorted(chosen)]))
    arrays = ix.build_arrays(d, data.products[d], parts, global_where)
    # Replay product-major results in canonical gate order at validation time.
    ix.require(list(chosen) == sorted(chosen), 'signed smoke gate order')
    index = arrays['index']
    codes = [p.codes() for p in parts]
    tables = tuple(np.empty((len(c), len(points.point.DETAIL))) for c in codes)
    points.fill(d, parts, codes, tables, 2, False)
    where = dict(index=index, offsets=offsets, full=global_where['full'])
    grid = (Path('.'), {'stats': {ix.TARGET: len(where['full'])}})
    _, errors = points.verify_points(d, tables, where, grid, p40_test.read_from(native),
                                     data.static[d][len(ix.ARMS):])
    states = ix.draw.state_order(parts)
    weights = [replay.boot.alerts.weights(part, state) for part, state in zip(parts, states, strict=True)]
    records = []
    for part, code, w, state in zip(parts, codes, weights, states, strict=True):
        current = (replay.boot.precision.compute(part, code, w[1]) if d == points.h.K
                   else replay.boot.alerts.compute(part, code, w))
        at = np.unique([0, len(code) // 2, len(code) - 1])
        baseline = ix.draw.estimates(part, code[at], state, d == points.h.K)
        if d == points.h.K:
            np.testing.assert_array_equal(current[at].view(np.uint64), baseline['rank'].view(np.uint64))
        else:
            tp, fp, auc = replay.boot.alerts.expand(current[at], w)
            np.testing.assert_array_equal(tp, baseline['alarms'][:, :, 0])
            np.testing.assert_array_equal(fp, baseline['alarms'][:, :, 1])
            np.testing.assert_array_equal(auc.view(np.uint64), baseline['rank'].view(np.uint64))
        records.append([current])
    den = np.stack([w[3] for w in weights])
    controls = replay.joint.gather(records, index[:, :ix.NREF], den)
    original = ix.draw.reference(d, ix.REF)
    for got, k in zip(controls, ([4] if d == points.h.K else [0, 1, 3]), strict=True):
        np.testing.assert_array_equal(got, original[k].T)
    coords = index[:, ix.NREF:]
    observed = replay.joint.evaluate(coords, replay.joint.expand_ptr(records), den, replay.joint.reference(controls))
    python = ix.draw.compare_all(replay.joint.gather(records, coords, den), controls, ix.REF)
    for key, result in zip(replay.OUTPUTS, python, strict=True):
        np.testing.assert_array_equal(observed[key], result)
        np.testing.assert_array_equal(observed[key], np.concatenate(expected[key]))
    print('signed P39 overlap smoke', d, 'gates', list(chosen), 'positions', len(where['full']),
          'max point difference', max(errors), 'draws', ix.draw.REPS, flush=True)


def real(gates):
    ix.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU-only E006 runtime')
    ix.install()
    summary = replay.p39_summary()
    if not gates:
        available = replay.p39_positions(summary[1], range(ix.GATE_COUNT))
        witnesses = [g for g, (flat, _) in available.items() if len(flat)]
        preferred = [g for g in (16, 179, 211) if g in witnesses]
        gates = tuple(dict.fromkeys((*preferred, *witnesses)))[:4]
    gates = sorted(set(gates))
    data = ix.inputs()
    with TemporaryDirectory(prefix='mc-replay-smoke-', dir=ix.R / 'tmp') as folder:
        scratch = Path(folder)
        alerts = SimpleNamespace(ROOT=scratch, hashfile=ix.hashfile, require=ix.require, digest=ix.digest,
                                 draw=ix.draw)
        joint = SimpleNamespace(ROOT=scratch, HERE=ix.P33)
        with (patch.object(replay.boot.alerts, 'g', alerts), patch.object(replay.joint, 'g', joint),
              patch.object(replay.joint, 'ROOT', scratch), patch.object(points.point, 'SCRATCH', scratch),
              patch.dict(os.environ, TMPDIR=str(scratch))):
            replay.boot.alerts.prepare()
            replay.joint.prepare()
            for d in ix.DS:
                compare_true(d, data, gates, summary)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--real', nargs='*', type=int)
    args = cli.parse_args()
    if args.real is None:
        unittest.main(argv=[__file__], verbosity=2)
    else:
        real(args.real)
