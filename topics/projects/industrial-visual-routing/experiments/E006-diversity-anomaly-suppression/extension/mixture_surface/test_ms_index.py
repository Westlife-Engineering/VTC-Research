"""Exercise the P44 adapters and compare a small real replay with signed P39."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import ms_index as ix
import ms_points as points
import ms_probe
import ms_replay as replay
import su_index as original
import te_bootstrap
import te_index

CUT = .435696935861624


def coordinates(u, line, state, drop_fp=None, drop_both=None):
    n = len(u)
    return dict(u=np.asarray(u, np.uint16), line=np.asarray(line, np.uint8),
                state=np.asarray(state, np.uint16),
                drop_fp=np.asarray(drop_fp if drop_fp is not None else [False] * n, bool),
                drop_both=np.asarray(drop_both if drop_both is not None else [False] * n, bool))


class SurfaceIndexTest(unittest.TestCase):
    def test_scoped_index_round_trip(self):
        cp = np.array([0., .5, 1., np.inf])
        axes = {key: np.array([-1., 0., 1., np.inf]) for key in ix.RISK}
        axes[ix.CP] = cp
        rows = {key: coordinates([], [], []) for key in ix.RISK}
        rows[ix.RISK[0]] = coordinates([0, 1], [0, 7], [0, 3])
        rows[ix.RISK[-1]] = coordinates([2, 3], [2, 7], [1, 2])
        jobs = [(key, 0, len(cp)) for key in ix.RISK]
        rng = np.random.default_rng(44)
        values = rng.choice([0., -0., .5, np.nextafter(.5, 1.), 1.], (20, len(ix.COLUMNS)))
        seq = np.arange(len(values))[::-1]
        risk = rng.choice([-1., 0., 1.], (len(ix.RISK), len(seq)))
        concentration = rng.choice([0., .5, 1.], len(seq))
        d = ix.DS[0]

        def part():
            return ix.fold.Product('toy', seq, 5, values, ix.fold.canonical(values), None, [], [], {})

        def library(dataset, grid):
            self.assertEqual(dataset, d)
            cal = SimpleNamespace(sha256='cal')
            test = SimpleNamespace(sha256='test', products=['toy'])
            return cal, test, [], (part(),), risk, concentration

        with TemporaryDirectory(prefix='p44-index-unit-', dir=ix.R / 'tmp') as tmp:
            scratch = Path(tmp)
            (scratch / 'tmp').mkdir()
            path = scratch / 'index'
            grid = scratch / 'scan', {'counts': {ix.TARGET: 4}}, axes

            def allocate(tag, parents, **scope):
                self.assertEqual((tag, parents, scope['dataset']), (ix.tag(d), ['scan'], d))
                path.mkdir()
                (path / 'config.json').write_text('{}')
                return path

            scan = SimpleNamespace(
                open_grid=lambda: grid, tasks=lambda _: jobs, name=ix.scan.name,
                read=lambda _, job, fields: {k: rows[job[0]][k] for k in fields},
            )
            position_fn = ix.bind(original.positions, dict(ix._index, scan=scan))

            def positions(grid, jobs, expected):
                ix.coordinate_width(grid[2], jobs, expected)
                return position_fn(grid, jobs, expected)

            ns = dict(ix._index, scan=scan, R=scratch, allocate=allocate, run_dir=lambda _: path,
                      check=lambda grid=None: 'scratch', library=library, positions=positions)
            build = ix.bind(ix.build, ns)
            build(d, False)
            build(d, True)
            receipt, arrays = ix.bind(ix.read_index, ns)(d)
            np.testing.assert_array_equal(arrays['offsets'], [0, 2, 2, 2, 2, 4])
            idx = arrays['index'][0, len(ix.REF):]
            np.testing.assert_array_equal(idx[arrays['owners'][arrays['slots']]], idx)
            self.assertEqual(receipt['distinct'], len(arrays['owners']))
            k = 0
            for j, key in enumerate(ix.RISK):
                for u, line, state in zip(*(rows[key][col] for col in ('u', 'line', 'state')), strict=True):
                    low, upper, other = ix.ACTIONS[line]
                    chosen = np.where(risk[j, seq] < axes[key][state], low,
                                      np.where(concentration[seq] >= cp[u], upper, other))
                    expected = values[np.arange(len(seq)), chosen]
                    observed = part().recover(arrays['code00'][idx[k:k + 1]]).ravel()
                    np.testing.assert_array_equal(observed.view(np.uint64), expected.view(np.uint64))
                    k += 1

    def test_independent_coordinate_widths_and_private_states(self):
        axes = dict.fromkeys(ix.RISK, np.arange(16400))
        axes[ix.CP] = np.arange(16398)
        jobs = ix.scan.tasks(axes)
        self.assertEqual(len(jobs), 855)
        ix.coordinate_width(axes, jobs, 56_297)
        with self.assertRaisesRegex(ValueError, 'slot width'):
            ix.coordinate_width(axes, jobs, 2**32)
        with self.assertRaisesRegex(ValueError, 'tile-local coordinate'):
            ix.coordinate_width(axes, [(ix.RISK[0], 0, 16398)], 56_297)
        self.assertEqual(ix.tag('VisA'), 'mixture-surface-index-VisA')
        self.assertEqual(replay.boot.tag('VisA'), 'mixture-surface-bootstrap-VisA')
        self.assertEqual(replay.joint.tag('VisA'), 'mixture-surface-joint-VisA')
        self.assertIs(te_bootstrap.g, te_index)
        self.assertIsNot(replay.boot.alerts, te_bootstrap.alerts)
        self.assertIsNot(replay.boot.precision, te_bootstrap.precision)
        self.assertIsNot(points.point, points.surface.point)
        self.assertIs(replay.joint.boot, replay.boot)
        self.assertIs(replay.joint.g.read_index, ix.read_index)

    def test_overlap_repeated_cut_and_empty_blocks(self):
        p39 = replay.p39
        risk_axis = np.array([0., 1., np.inf])
        levels = np.array([-.1, .2, .3, .8, 1.5])
        axes = {key: risk_axis for key in ix.RISK}
        axes[ix.CP] = np.array([0., .5, 1., np.inf])
        first = ix.RISK[0]
        jobs = [(key, a, b) for key in ix.RISK for a, b in ((0, 2), (2, 4))]
        rows = {job: coordinates([], [], []) for job in jobs}
        rows[jobs[0]] = coordinates([1, 1], [0, 7], [0, 2], [0, 1], [0, 1])
        rows[jobs[1]] = coordinates([3], [2], [1])
        risk_id = p39.ix.RISK_ID[first]
        size = len(p39.t.RISK)
        all_cuts = np.tile(risk_axis, size)
        offsets = np.r_[np.zeros(risk_id + 1, dtype=np.int64),
                        np.full(size - risk_id, 5, dtype=np.int64)]
        cell = risk_id * len(levels)
        history = dict(
            cp_levels=levels, offsets=offsets, risk_cuts=all_cuts,
            risk_cut_offsets=np.arange(size + 1, dtype=np.int64) * len(risk_axis),
            loc=np.array([[cell + 1, 0, 0, 0, 0], [cell + 1, 7, 2, 1, 1],
                          [cell + 2, 0, 0, 0, 0], [cell + 2, 7, 2, 1, 1],
                          [cell + 4, 2, 1, 0, 0]], dtype=np.uint16),
        )
        grid = Path('.'), {'counts': {ix.TARGET: 3}}, axes
        totals = np.array([0, 2, *([3] * (len(jobs) - 1))], dtype=np.int64)
        with patch.object(ix.scan, 'tasks', return_value=jobs), patch.object(
            ix.scan, 'read', side_effect=lambda _, job, fields: {k: rows[job][k] for k in fields}
        ):
            new, old, coverage = replay.matched_positions(grid, totals, history)
            np.testing.assert_array_equal(new, [0, 1, 0, 1, 2])
            np.testing.assert_array_equal(old, np.arange(5))
            self.assertEqual(coverage[first], [0, 2, 2, 0, 1])
            self.assertTrue(all(sum(coverage[key]) == 0 for key in ix.RISK[1:]))
            rows[jobs[0]]['drop_fp'][1] = False
            with self.assertRaisesRegex(ValueError, 'full P39 coordinates and omissions'):
                replay.matched_positions(grid, totals, history)

    def test_joint_tiled_read_uses_requested_order_and_rejects_single_bit_mismatch(self):
        values = dict(counts=np.arange(56, dtype=np.int16).reshape(7, 8),
                      against=np.arange(168, dtype=np.int16).reshape(7, 24),
                      mask=np.arange(1750).astype(np.uint8).reshape(7, 250))
        asked = []

        def tile(start):
            asked.append(start)
            return {k: x[start:start + 3] for k, x in values.items()}

        slots = np.array([6, 0, 5, 5, 1], dtype=np.uint32)
        actual = replay.selected_outcomes(SimpleNamespace(size=7, width=3, tile=tile), slots)
        expected = {k: x[slots] for k, x in values.items()}
        self.assertEqual(asked, [0, 3, 6])
        replay.verify_outcomes(actual, expected, 'exact coverage')
        actual['mask'][2, 123] ^= np.uint8(4)
        with self.assertRaisesRegex(ValueError, 'exact coverage mask'):
            replay.verify_outcomes(actual, expected, 'exact coverage')


def real_prior():
    ix.install()
    data = ix.h.inputs()
    axes = ix.h.axis_arrays(data)
    record, history = replay.read_p39()
    parent = ix.h.history()
    cp = int(np.searchsorted(axes[ix.CP], CUT))
    level = replay.p39.t.LEVELS.index(CUT)
    pieces, locations, groups, native = [], [], [], {}
    total = 0
    for j, key in enumerate(ix.RISK):
        products = {d: ix.h.Library(data, key, d) for d in ix.DS}
        for lib in products.values():
            lib.update(axes[ix.CP][cp])
        cell = ix.h.reduce_state(products, axes[key], cp)
        ms_probe.compare(cell, parent, (key, level), axes[key])
        risk_id = replay.p39.ix.RISK_ID[key]
        start, stop = history['offsets'][risk_id:risk_id + 2]
        start, stop = start + np.searchsorted(
            history['loc'][start:stop, 0],
            risk_id * len(history['cp_levels']) + np.array([level, level + 1]))
        ix.require(stop - start == len(cell['line']) > 0, 'real P44/P39 smoke point coverage')
        at = np.unique(np.linspace(0, stop - start - 1, 7, dtype=np.int64))
        groups.append((j, axes[key], slice(total, total + len(at))))
        job = (key, cp, cp + 1)
        native[job] = {name: cell[name][at] for name in cell if name.endswith(('_counts', '_rank', '_minimum'))}
        pieces.append({name: cell[name][at] for name in ('u', 'line', 'state')})
        locations.append(start + at)
        total += len(at)
        print('P44 real native', key, cp, len(cell['line']), len(at), flush=True)
    coords = {name: np.concatenate([row[name] for row in pieces]) for name in pieces[0]}
    jobs = list(native)
    offsets = np.array([0, *(group[2].stop for group in groups)], np.int64)
    grid = parent[0], {'counts': {ix.TARGET: total}}, axes
    scanner = SimpleNamespace(open_grid=lambda: grid, tasks=lambda _: jobs, name=ix.scan.name,
                              read=lambda _, job, fields: {k: native[job][k] for k in fields})
    verify_points = ix.bind(points.verify_points, dict(points._points, scan=scanner))
    alerts, precision = replay.boot.alerts, replay.boot.precision
    with TemporaryDirectory(dir=ix.R / 'tmp', prefix='p44-real-') as folder:
        scratch = Path(folder)
        with patch.object(points.point, 'SCRATCH', scratch), patch.object(
            alerts, 'g', SimpleNamespace(ROOT=scratch, hashfile=ix.hashfile,
                                         digest=ix.digest, require=ix.require, draw=ix.draw)
        ), patch.object(replay.joint, 'ROOT', scratch), patch.object(
            replay.joint, 'g', SimpleNamespace(HERE=ix.P33, ROOT=scratch)
        ), patch.dict('os.environ', TMPDIR=folder):
            alerts.prepare()
            replay.joint.prepare()
            for d in ix.DS:
                _, _, _, parts, risk, concentration = ix.library(d, grid)
                index = np.empty((len(parts), len(ix.REF) + total), np.uint32)
                codes = []
                for part, output in zip(parts, index, strict=True):
                    probes = ix.index_product(part, risk, concentration, axes[ix.CP], groups, coords, output)
                    code = part.codes()
                    ix.replay(part, code, probes)
                    codes.append(code)
                observed = tuple(np.empty((len(code), len(points.point.DETAIL))) for code in codes)
                points.point.fill(d, parts, codes, observed, 2, False)
                _, error = verify_points(d, observed, dict(index=index, offsets=offsets))
                states = ix.draw.state_order(parts)
                weights = [alerts.weights(part, state) for part, state in zip(parts, states, strict=True)]
                den = np.stack([w[3] for w in weights])
                tables = [[precision.compute(p, c, w[1]) if d == ix.h.K else alerts.compute(p, c, w)]
                          for p, c, w in zip(parts, codes, weights, strict=True)]
                ref = replay.joint.gather(tables, index[:, :len(ix.REF)], den)
                frozen = ix.draw.reference(d, ix.REF)
                for actual, k in zip(ref, [4] if d == ix.h.K else [0, 1, 3], strict=True):
                    np.testing.assert_array_equal(actual, frozen[k].T)
                actual = replay.joint.evaluate(index[:, len(ix.REF):], replay.joint.expand_ptr(tables),
                                               den, replay.joint.reference(ref))
                reference = replay.p39_outcomes(d, record, history, np.concatenate(locations))
                replay.verify_outcomes(actual, reference, 'P44 real P39 replay ' + d)
                print('P44 real paired', d, total, 'max error', max(error),
                      'joint draws', ix.draw.REPS, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--prior', action='store_true')
    args = parser.parse_args()
    if args.prior:
        real_prior()
    else:
        unittest.main(argv=[__file__])
