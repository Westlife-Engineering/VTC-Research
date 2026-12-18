"""Exercise the range adapters without creating P37 evidence."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
from types import FunctionType, SimpleNamespace
import os
import unittest
from unittest.mock import patch

import numpy as np

import sr_index as ix
import sr_points as points
import sr_replay as replay
import te_bootstrap
import te_index

CUT = .435696935861624


def bind(function, **bindings):
    return FunctionType(function.__code__, dict(function.__globals__, **bindings), function.__name__)


def direct(part, action, risk, cp, thresholds, levels):
    low, upper, other = action
    chosen = np.where(risk[None, :] < thresholds[:, None], low,
                      np.where(cp[None, :] >= levels[:, None], upper, other))
    return part.values[np.arange(len(part.seq)), chosen]


def coordinates(u, line, state):
    return dict(u=np.asarray(u, np.uint16), line=np.asarray(line, np.uint8),
                state=np.asarray(state, np.uint16))


def jobs_for(keys):
    return [(key, 0, len(ix.LEVELS)) for key in keys]


class RangeIndexTest(unittest.TestCase):
    def test_variable_width_tiles_keep_empty_offsets_and_exact_bounds(self):
        keys = ix.RISK[0], ix.RISK[1], ix.RISK[-1]
        axes = {keys[0]: np.array([0., np.inf]), keys[1]: np.array([-1., 0., 1., np.inf]),
                keys[2]: np.array([-2., -1., 0., .25, .5, np.inf])}
        rows = {keys[0]: coordinates([0, 0, 0], [0, 0, 1], [0, 1, 0]),
                keys[1]: coordinates([], [], []),
                keys[2]: coordinates([0, 0, 28], [7, 7, 1], [2, 5, 0])}
        jobs = jobs_for(keys)
        grid = Path('.'), {}, axes
        read = bind(ix.positions, scan=SimpleNamespace(read=lambda _, job, fields: rows[job[0]]))
        offsets, data = read(grid, jobs, 6)
        np.testing.assert_array_equal(offsets, [0, 3, 3, 6])
        np.testing.assert_array_equal(data['state'], [0, 1, 0, 2, 5, 0])
        groups = ix.slices(axes, jobs, offsets)
        self.assertEqual([(j, len(axis), span) for j, axis, span in groups],
                         [(0, 2, slice(0, 3)), (len(ix.RISK) - 1, 6, slice(3, 6))])
        rows[keys[0]]['state'][1] = 2
        with self.assertRaisesRegex(ValueError, 'point bounds'):
            read(grid, jobs, 6)
        rows[keys[0]]['state'][1] = 0
        with self.assertRaisesRegex(ValueError, 'point order'):
            read(grid, jobs, 6)
        with self.assertRaisesRegex(ValueError, 'one range tile'):
            ix.slices(axes, [jobs[0], jobs[0]], np.array([0, 3, 6]))

    def test_bitwise_recovery_and_duplicate_owners_across_widths(self):
        rng = np.random.default_rng(37)
        near = np.nextafter(.5, 1.)
        values = rng.choice(np.array([0., -0., .5, near, 1.]), (16, len(ix.COLUMNS)))
        seq = np.arange(len(values))[::-1]
        part = ix.fold.Product('toy', seq, 5, values, ix.fold.canonical(values), None, [], [], {})
        keys = ix.RISK[0], ix.RISK[-2], ix.RISK[-1]
        risk = np.zeros((len(ix.RISK), len(seq)))
        risk[0] = rng.choice([-1., 0., 1.], len(seq))
        risk[-2] = risk[0]
        risk[-1] = rng.choice([-2., -1., 0., .25, .5, near], len(seq))
        cp = rng.choice([.35, CUT, .7], len(seq))
        axes = {key: np.r_[np.unique(risk[ix.RISK_ID[key]]), np.inf] for key in keys}
        level = np.asarray(ix.LEVELS)
        active = [coordinates(*np.nonzero(np.ones((len(level), len(ix.ACTIONS), len(axes[key])), bool)))
                  for key in keys]
        offsets = np.r_[0, np.cumsum([len(row['u']) for row in active])]
        data = {key: np.concatenate([row[key] for row in active]) for key in active[0]}
        index = np.full(len(ix.REF) + offsets[-1], np.iinfo(np.uint32).max, dtype=np.uint32)
        groups = ix.slices(axes, jobs_for(keys), offsets)
        probes = ix.index_product(part, risk, cp, level, groups, data, index)
        codes = part.codes()
        ix.surface.replay(part, codes, probes)
        for j, axis, group in groups:
            rows = active[keys.index(ix.RISK[j])]
            ids = index[len(ix.REF):][group]
            for i, action in enumerate(ix.ACTIONS):
                chosen = rows['line'] == i
                expected = direct(part, action, risk[j, seq], cp[seq], axis[rows['state'][chosen]],
                                  level[rows['u'][chosen]])
                np.testing.assert_array_equal(part.recover(codes[ids[chosen]]).T.view(np.uint64),
                                              expected.view(np.uint64))
        with TemporaryDirectory(prefix='sr-index-test-', dir=ix.R / 'tmp') as folder:
            dest = Path(folder)
            scratch = dest / 'scratch'
            scratch.mkdir()
            stamp = ix.write_book(scratch, dest / 'code00.npy', part, probes, False)
            np.testing.assert_array_equal(ix.draw.reopen(dest, {'code00': stamp})['code00'], codes)
        owners, slots = ix.reduce_columns(index[None, len(ix.REF):])
        np.testing.assert_array_equal(index[len(ix.REF) + owners[slots]], index[len(ix.REF):])
        n = offsets[1]
        np.testing.assert_array_equal(slots[:n], slots[n:2 * n])
        self.assertTrue(np.any(np.signbit(part.recover(codes)) & (part.recover(codes) == 0)))

    def test_all_native_positions_and_omissions_are_checked(self):
        d = ix.DS[0]
        keys = ix.RISK[:3]
        jobs = jobs_for(keys)
        rng = np.random.default_rng(371)
        count = len(ix.REF) + 5
        tables = tuple(rng.integers(0, 8, (count, len(points.point.DETAIL))).astype(np.float64)
                       for _ in range(3))
        index = np.broadcast_to(np.arange(count, dtype=np.uint32), (len(tables), count))
        offsets = np.array([0, 2, 2, 5], np.int64)
        grid = (Path('.'), {'counts': {ix.TARGET: 5}}, {})
        den = points.h.hf.DEN[d]
        refs, controls = points.point.refs(tables, index, den, True)
        native = {}
        for j, (key, _, _) in enumerate(jobs):
            cols = index[:, len(ix.REF) + offsets[j]:len(ix.REF) + offsets[j + 1]]
            packed = np.stack([table[row] for table, row in zip(tables, cols, strict=True)])
            summary = ix.draw.point_summary(packed, den)
            native[key] = {d + '_counts': summary[:, :7], d + '_rank': summary[:, 7:],
                           d + '_minimum': ix.draw.minimum(packed, controls)}
        check = bind(points.verify_points, scan=SimpleNamespace(
            tasks=lambda: jobs, read=lambda _, job, fields: {k: native[job[0]][k] for k in fields},
            name=ix.scan.name))
        data = dict(index=index, offsets=offsets)
        expected, error = check(d, tables, data, grid)
        np.testing.assert_array_equal(expected, refs)
        np.testing.assert_array_equal(error, np.zeros(16))
        native[keys[-1]][d + '_minimum'][2, 1] += 1
        with self.assertRaisesRegex(ValueError, 'omission mismatch'):
            check(d, tables, data, grid)

    def test_stage_state_and_tags_are_private(self):
        d = ix.DS[0]
        self.assertEqual(ix.tag(d), 'range-index-' + d)
        self.assertEqual(replay.boot.tag(d), 'range-bootstrap-' + d)
        self.assertEqual(replay.joint.tag(d), 'range-joint-' + d)
        self.assertIsNot(replay.boot, te_bootstrap)
        self.assertIs(te_bootstrap.g, te_index)
        self.assertIsNot(replay.boot.alerts, te_bootstrap.alerts)
        self.assertIsNot(replay.boot.precision, te_bootstrap.precision)
        self.assertIs(replay.joint.boot, replay.boot)
        self.assertEqual((ix.draw.REPS, ix.draw.DRAWS), (2000, 2001))
        self.assertEqual(len(ix.LEVELS), 29)
        self.assertEqual(len(ix.RISK), 2467)


def prior_coordinates(grid):
    axes = grid[2]
    cp = axes[ix.CP]
    old_cut = int(np.searchsorted(cp, CUT))
    for phase in ('cal', 'test'):
        for d in ix.DS:
            scores = axes[f'{ix.CP}-{phase}-{d}']
            np.testing.assert_array_equal(scores >= CUT, scores >= cp[old_cut])
    jobs = ix.surface.scan.tasks(axes)
    selected = [(i, job) for i, job in enumerate(jobs) if job[1] <= old_cut < job[2]]
    keys = [job[0] for _, job in selected]
    ix.require(tuple(keys) == ix.h.RISK, 'prior signal map')
    rows = []
    for i, job in selected:
        row = ix.surface.scan.read(grid, job)
        at = np.flatnonzero(row['u'] == old_cut)
        ix.require(len(at) > 0, 'original CP31 witness has passing locations')
        probes = at[np.unique(np.linspace(0, len(at) - 1, 13, dtype=int))]
        native = {key: x[probes] for key, x in row.items()
                  if key.endswith(('_counts', '_rank', '_minimum'))}
        rows.append((i, len(row['u']), probes, native,
                     coordinates(np.full(len(probes), ix.LEVELS.index(CUT)),
                                 row['line'][probes], row['state'][probes])))
    return keys, rows


def prior_joint(d, old_slots):
    base = ix.run_dir('surface-joint-' + d)
    path = base / 'accepted.json'
    record = ix.load(path)
    ix.require(base.name == record['run'] and ix.hashfile(base / 'config.json') == record['config']
               and tuple(record['spec']['reference']) == ix.REF
               and tuple(record['spec']['columns']) == ix.draw.FIELDS, 'old joint design')
    names = ('counts', 'against', 'mask')
    result = []
    for key in names:
        blocks = {}
        for slot in old_slots:
            a = int(slot) // replay.joint.BLOCK * replay.joint.BLOCK
            if a not in blocks:
                folder = base / 'tiles' / f'{a:08d}'
                meta = folder / 'accepted.json'
                ix.require(record['tiles'][str(a)] == ix.hashfile(meta), 'old joint tile receipt')
                mark = ix.load(meta)
                ix.require(mark['spec'] == dict(stamp=ix.digest(record['spec']), first=a,
                           stop=min(a + replay.joint.BLOCK, record['unique'])), 'old joint tile span')
                blocks[a] = ix.draw.reopen(folder, {key: mark['files'][key]})[key]
        result.append(np.stack([blocks[int(slot) // replay.joint.BLOCK * replay.joint.BLOCK]
                               [int(slot) % replay.joint.BLOCK] for slot in old_slots]))
    return result


def check_prior(d, grid, keys, rows, stamp):
    _, _, _, parts, old_risk, cp = ix.surface.library(d, grid)
    offsets = np.r_[0, np.cumsum([len(row[2]) for row in rows])]
    groups = ix.slices(grid[2], jobs_for(keys), offsets)
    native = {key: np.concatenate([row[3][key] for row in rows]) for key in rows[0][3]}
    coords = {key: np.concatenate([row[4][key] for row in rows]) for key in rows[0][4]}
    risk = np.zeros((len(ix.RISK), old_risk.shape[1]))
    risk[[ix.RISK_ID[key] for key in keys]] = old_risk
    index = np.full((len(parts), len(ix.REF) + offsets[-1]), np.iinfo(np.uint32).max, dtype=np.uint32)
    codes = []
    for i, part in enumerate(parts):
        probes = ix.index_product(part, risk, cp, np.array(ix.LEVELS), groups, coords, index[i])
        code = part.codes()
        ix.surface.replay(part, code, probes)
        codes.append(code)
    tables = tuple(np.empty((len(x), len(points.point.DETAIL))) for x in codes)
    points.point.fill(d, parts, codes, tables, 2, False)
    den = ix.h.hf.DEN[d]
    _, controls = points.point.refs(tables, index, den, d != ix.h.K)
    candidates = index[:, len(ix.REF):]
    errors = points.point.verify_cell(tables, candidates, den, controls, native[d + '_counts'],
                                      native[d + '_rank'], native.get(d + '_minimum'), 'prior ' + d)
    alerts, precision = replay.boot.alerts, replay.boot.precision
    states = ix.draw.state_order(parts)
    weights = [alerts.weights(part, state) for part, state in zip(parts, states, strict=True)]
    tables = [[(precision.compute(part, code, weight[1]) if d == ix.h.K
                else alerts.compute(part, code, weight))]
              for part, code, weight in zip(parts, codes, weights, strict=True)]
    den = np.stack([weight[3] for weight in weights])
    ref = replay.joint.gather(tables, index[:, :len(ix.REF)], den)
    original = ix.draw.reference(d, ix.REF)
    for got, key in zip(ref, ([4] if d == ix.h.K else [0, 1, 3]), strict=True):
        np.testing.assert_array_equal(got, original[key].T)
    expected = ix.draw.compare_all(replay.joint.gather(tables, candidates, den), ref, ix.REF)
    actual = replay.joint.evaluate(candidates, replay.joint.expand_ptr(tables), den, replay.joint.reference(ref))
    base = ix.run_dir(ix.surface.tag(d))
    record = ix.load(base / 'accepted.json')
    ix.require(record['stamp'] == stamp and record['dataset'] == d and record['run'] == base.name
               and record['config'] == ix.hashfile(base / 'config.json'), 'old index receipt')
    original_index = ix.draw.reopen(base, {k: record['files'][k] for k in ('offsets', 'slots')})
    old_offsets = original_index['offsets']
    old_positions = []
    for job, size, at, _, _ in rows:
        ix.require(old_offsets[job + 1] - old_offsets[job] == size, 'old point offsets')
        old_positions.append(old_offsets[job] + at)
    old_slots = original_index['slots'][np.concatenate(old_positions)]
    recorded = prior_joint(d, old_slots)
    for name, py, old in zip(('counts', 'against', 'mask'), expected, recorded, strict=True):
        np.testing.assert_array_equal(actual[name], py)
        np.testing.assert_array_equal(actual[name], old)
    print('P34 read-only witness', d, 'positions', int(offsets[-1]), 'max error', errors.max(),
          'bootstrap draws', ix.draw.REPS, flush=True)


def prior():
    ix.install()
    grid = ix.surface.scan.open_grid()
    stamp = ix.surface.check(grid)
    keys, rows = prior_coordinates(grid)
    with TemporaryDirectory(prefix='sr-index-prior-', dir=ix.R / 'tmp') as folder:
        scratch = Path(folder)
        alerts = SimpleNamespace(ROOT=scratch, require=ix.require, hashfile=ix.hashfile,
                                 digest=ix.digest, draw=ix.draw)
        joint = SimpleNamespace(HERE=ix.P33, ROOT=scratch)
        with (patch.object(replay.boot.alerts, 'g', alerts), patch.object(replay.joint, 'g', joint),
              patch.object(replay.joint, 'ROOT', scratch), patch.object(points.point, 'SCRATCH', scratch),
              patch.dict(os.environ, TMPDIR=str(scratch))):
            replay.boot.alerts.prepare()
            replay.joint.prepare()
            for d in ix.DS:
                check_prior(d, grid, keys, rows, stamp)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--prior', action='store_true')
    args = parser.parse_args()
    if args.prior:
        prior()
    else:
        unittest.main(argv=[__file__], verbosity=2)
