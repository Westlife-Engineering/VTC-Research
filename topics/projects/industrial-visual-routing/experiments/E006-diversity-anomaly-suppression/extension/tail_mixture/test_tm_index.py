"""P39 index and replay adapter regressions, with a read-only P37 witness."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import tm_index as ix
import tm_points as points
import tm_replay as replay
from tm_test import Witness
import sr_replay as previous_replay
import te_bootstrap
import te_index

CUT = .435696935861624


def coordinates(u, line, state):
    return dict(u=np.asarray(u, np.uint16), line=np.asarray(line, np.uint8),
                state=np.asarray(state, np.uint16))


class MixtureIndexTest(unittest.TestCase):
    def test_scratch_index_build_reads_and_verifies_exact_score_codes(self):
        keys = ix.RISK[0], ix.RISK[1], ix.RISK[-1]
        jobs = [(key, 0, len(ix.LEVELS)) for key in keys]
        levels = np.asarray(ix.LEVELS)
        axes = {keys[0]: np.array([-1., 0., np.inf]), keys[1]: np.array([2., np.inf]),
                keys[2]: np.array([-1., 0., 1., np.inf]), ix.CP: levels}
        rows = {keys[0]: coordinates([0, 0], [0, 1], [0, 2]),
                keys[1]: coordinates([], [], []),
                keys[2]: coordinates([0, 14], [0, 7], [1, 3])}
        rng = np.random.default_rng(39)
        values = rng.choice(np.array([0., -0., .5, np.nextafter(.5, 1.), 1.]), (20, len(ix.COLUMNS)))
        seq = np.arange(len(values))[::-1]
        risk = np.zeros((len(ix.RISK), len(seq)), np.float64)
        risk[0] = rng.choice([-1., 0.], len(seq))
        risk[-1] = rng.choice([-1., 0., 1.], len(seq))
        cp = rng.choice([.35, CUT, .7], len(seq))
        dataset = ix.DS[0]
        ref = SimpleNamespace(sha256='cal')
        query = SimpleNamespace(sha256='test', products=['toy'])

        def library(d, grid):
            self.assertEqual(d, dataset)
            part = ix.fold.Product('toy', seq, 5, values, ix.fold.canonical(values), None, [], [], {})
            return ref, query, [], (part,), risk, cp

        with TemporaryDirectory(prefix='tm-index-unit-', dir=ix.R / 'tmp') as folder:
            scratch = Path(folder)
            (scratch / 'tmp').mkdir()
            base = scratch / 'scan'
            path = scratch / 'index'
            grid = base, {'counts': {ix.TARGET: 4}}, axes

            def allocate(tag, parents, **scope):
                self.assertEqual((tag, parents, scope['dataset']), (ix.tag(dataset), [base.name], dataset))
                path.mkdir()
                (path / 'config.json').write_text('{}')
                return path

            scan = SimpleNamespace(open_grid=lambda: grid, tasks=lambda: jobs, name=ix.scan.name,
                                   read=lambda _, job, fields: {key: rows[job[0]][key] for key in fields})
            positions = ix._reuse(ix.positions, dict(ix.positions.__globals__, scan=scan))
            slices = ix._reuse(ix.slices, dict(ix.slices.__globals__, scan=scan))
            test = dict(ix._index, scan=scan, R=scratch, allocate=allocate, run_dir=lambda _: path,
                        check=lambda grid=None: 'scratch', library=library, positions=positions, slices=slices)
            build = ix._reuse(ix.build, test)
            read = ix._reuse(ix.read_index, test)
            build(dataset, False)
            build(dataset, True)
            record, arrays = read(dataset, ('index', 'offsets', 'owners', 'slots', 'code00'))
            np.testing.assert_array_equal(arrays['offsets'], [0, 2, 2, 4])
            index, code = arrays['index'][0], arrays['code00']
            np.testing.assert_array_equal(index[len(ix.REF) + arrays['owners'][arrays['slots']]],
                                          index[len(ix.REF):])
            table = ix.fold.Product('toy', seq, 5, values, ix.fold.canonical(values), None, [], [], {})
            for key, first in ((keys[0], 0), (keys[2], 2)):
                for k, (u, line, state) in enumerate(zip(*rows[key].values(), strict=True)):
                    low, upper, other = ix.ACTIONS[line]
                    chosen = np.where(risk[ix.RISK_ID[key], seq] < axes[key][state], low,
                                      np.where(cp[seq] >= levels[u], upper, other))
                    expected = values[np.arange(len(seq)), chosen]
                    observed = table.recover(code[index[len(ix.REF) + first + k]:][:1]).ravel()
                    np.testing.assert_array_equal(observed.view(np.uint64), expected.view(np.uint64))
            self.assertEqual(record['distinct'], len(arrays['owners']))
            rows[keys[-1]]['state'][-1] = len(axes[keys[-1]])
            with self.assertRaisesRegex(ValueError, 'point bounds'):
                positions(grid, jobs, 4)
            rows[keys[-1]]['state'][-1] -= 1
            rows[keys[-1]]['u'][0] = 14
            rows[keys[-1]]['line'][0] = 7
            rows[keys[-1]]['state'][0] = 3
            with self.assertRaisesRegex(ValueError, 'point order'):
                positions(grid, jobs, 4)

    def test_point_adapter_checks_every_native_position_and_omission(self):
        dataset = ix.DS[0]
        keys = ix.RISK[:3]
        jobs = [(key, 0, len(ix.LEVELS)) for key in keys]
        n = len(ix.REF) + 5
        rng = np.random.default_rng(391)
        tables = tuple(rng.integers(0, 8, (n, len(points.point.DETAIL))).astype(np.float64)
                       for _ in range(3))
        index = np.broadcast_to(np.arange(n, dtype=np.uint32), (len(tables), n))
        offsets = np.asarray([0, 2, 2, 5], np.int64)
        den = ix.h.hf.DEN[dataset]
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
        verify = ix._reuse(points.verify_points, dict(points.verify_points.__globals__, scan=scan))
        grid = (Path('.'), {'counts': {ix.TARGET: 5}}, {})
        data = dict(index=index, offsets=offsets)
        original, error = verify(dataset, tables, data, grid)
        np.testing.assert_array_equal(original, reference)
        np.testing.assert_array_equal(error, np.zeros(16))
        native[keys[-1]][dataset + '_minimum'][2, 1] += 1
        with self.assertRaisesRegex(ValueError, 'omission mismatch'):
            verify(dataset, tables, data, grid)

    def test_private_workflows_and_signed_design(self):
        dataset = ix.DS[0]
        self.assertEqual(ix.tag(dataset), 'mixture-index-VisA')
        self.assertEqual(replay.boot.tag(dataset), 'mixture-bootstrap-VisA')
        self.assertEqual(replay.joint.tag(dataset), 'mixture-joint-VisA')
        self.assertEqual(ix.previous.tag(dataset), 'range-index-VisA')
        self.assertEqual(previous_replay.joint.tag(dataset), 'range-joint-VisA')
        self.assertEqual(len(ix.LEVELS), 15)
        self.assertEqual(len(ix.RISK), 3465)
        self.assertIs(te_bootstrap.g, te_index)
        self.assertIsNot(replay.boot.alerts, previous_replay.boot.alerts)
        self.assertIsNot(replay.boot.precision, previous_replay.boot.precision)
        self.assertIs(replay.joint.boot, replay.boot)
        self.assertIs(replay.joint.g.read_index, ix.read_index)
        self.assertIsNot(points.point, points.previous.point)
        self.assertIs(ix.library.__kwdefaults__['signals'], True)
        self.assertEqual((ix.draw.REPS, ix.draw.DRAWS), (2000, 2001))
        spec = ix._reuse(ix.spec, dict(ix.spec.__globals__, hashfile=lambda path: 'digest',
                         scan_receipt=lambda grid: (Path('.'), {'stamp': 'scan',
                                                       'counts': {ix.TARGET: 31}}, {}), run_dir=Path))()
        self.assertEqual(json.loads(json.dumps(spec)), spec)
        self.assertEqual(spec['jobs'], list(ix.RISK))
        self.assertEqual(spec['levels'], list(ix.LEVELS))


def prior_joint(dataset, prior_index, slots):
    """Read only the P37 joint blocks touched by these exact score slots."""
    base = ix.run_dir('range-joint-' + dataset)
    record = ix.load(base / 'accepted.json')
    spec = record['spec']
    ix.require(record['run'] == base.name and record['config'] == ix.hashfile(base / 'config.json')
               and spec['index'] == prior_index['stamp'] and tuple(spec['reference']) == ix.REF
               and tuple(spec['columns']) == ix.draw.FIELDS and spec['block'] == replay.joint.BLOCK
               and np.all(slots < record['unique']), 'P37 joint witness receipt')
    width = spec['block']
    names = ('counts', 'against', 'mask')
    blocks = {}
    for slot in slots:
        first = int(slot) // width * width
        if first in blocks:
            continue
        folder = base / 'tiles' / f'{first:08d}'
        path = folder / 'accepted.json'
        receipt = ix.load(path)
        ix.require(record['tiles'][str(first)] == ix.hashfile(path)
                   and receipt['spec'] == dict(stamp=ix.digest(spec), first=first,
                                              stop=min(first + width, record['unique'])),
                   'P37 joint witness tile')
        blocks[first] = ix.draw.reopen(folder, {key: receipt['files'][key] for key in names})
    return {key: np.stack([blocks[int(slot) // width * width][key][int(slot) % width]
                           for slot in slots]) for key in names}


def check_prior(dataset, prior, key, idx, features, axis, row, at, old_at):
    _, _, _, parts, _, _ = ix.previous.library(dataset, prior, signals=False)
    risk = np.column_stack([features[ph, dataset] for ph in ('cal', 'test')])
    cp = np.concatenate([prior[2][f'{ix.CP}-{ph}-{dataset}'] for ph in ('cal', 'test')])
    size = len(at)
    groups = [(0, axis, slice(0, size))]
    coords = {name: row[name][at] for name in ('u', 'line', 'state')}
    job = ix.scan.name(key, 0, len(ix.LEVELS)), 0, len(ix.LEVELS)
    index = np.full((len(parts), len(ix.REF) + size), np.iinfo(np.uint32).max, np.uint32)
    codes = []
    for part, dest in zip(parts, index, strict=True):
        probes = ix.index_product(part, risk, cp, np.asarray(ix.LEVELS), groups, coords, dest)
        code = part.codes()
        ix.surface.replay(part, code, probes)
        codes.append(code)

    names = [dataset + '_' + suffix for suffix in ('counts', 'rank', 'minimum')]
    native = {name: row[name][at] for name in names if name in row}
    scan = SimpleNamespace(tasks=lambda: [job], name=ix.scan.name,
                           read=lambda _, job, fields: {name: native[name] for name in fields})
    verify = ix._reuse(points.verify_points, dict(points.verify_points.__globals__, scan=scan))
    tables = tuple(np.empty((len(code), len(points.point.DETAIL))) for code in codes)
    points.point.fill(dataset, parts, codes, tables, 2, False)
    grid = (Path('.'), {'counts': {ix.TARGET: size}}, {})
    _, error = verify(dataset, tables, dict(index=index, offsets=np.asarray([0, size], np.int64)), grid)

    states = ix.draw.state_order(parts)
    alerts, precision = replay.boot.alerts, replay.boot.precision
    weights = [alerts.weights(part, state) for part, state in zip(parts, states, strict=True)]
    tables = [[(precision.compute(part, code, w[1]) if dataset == ix.h.K
                else alerts.compute(part, code, w))] for part, code, w in zip(parts, codes, weights, strict=True)]
    den = np.stack([w[3] for w in weights])
    reference = replay.joint.gather(tables, index[:, :len(ix.REF)], den)
    frozen = ix.draw.reference(dataset, ix.REF)
    for actual, field in zip(reference, ([4] if dataset == ix.h.K else [0, 1, 3]), strict=True):
        np.testing.assert_array_equal(actual, frozen[field].T)
    candidates = index[:, len(ix.REF):]
    predicted = ix.draw.compare_all(replay.joint.gather(tables, candidates, den), reference, ix.REF)
    actual = replay.joint.evaluate(candidates, replay.joint.expand_ptr(tables), den,
                                   replay.joint.reference(reference))
    record, arrays = ix.previous.read_index(dataset, ('offsets', 'slots'))
    offsets = arrays['offsets']
    ix.require(np.all(old_at < offsets[idx + 1] - offsets[idx]), 'P37 point offset')
    old = prior_joint(dataset, record, arrays['slots'][offsets[idx] + old_at])
    for name, py in zip(('counts', 'against', 'mask'), predicted, strict=True):
        np.testing.assert_array_equal(actual[name], old[name])
        np.testing.assert_array_equal(actual[name], py)
    print('P39 matched vertex', dataset, 'positions', size, 'max error', max(error),
          'bootstrap draws', ix.draw.REPS, flush=True)


def prior():
    ix.install()
    key = 'TM0006'
    idx = ix.RISK_ID[key]
    previous = ix.previous.scan.open_grid()
    original = ix.t.parent.open_grid()
    features = ix.t.prepare(original, prior=previous, indices=(idx,))
    data = ix.t.inputs({split: {idx: value[0]} for split, value in features.items()})
    guard = Witness(previous)
    row, axis, _ = ix.t.tile(data, idx, guard)
    ix.require(guard.matches == len(ix.LEVELS), 'P39 witness levels')
    source = ix.t.VERTICES[key]
    old = ix.previous.scan.read(previous, (source, 0, ix.previous.scan.WIDTH))
    shared = np.flatnonzero(row['u'] == ix.LEVELS.index(CUT))
    old_shared = np.flatnonzero(old['u'] == ix.previous.LEVELS.index(CUT))
    ix.require(len(shared) == len(old_shared) and len(shared) >= 13, 'P37 witness points')
    probes = np.unique(np.linspace(0, len(shared) - 1, 13, dtype=int))
    for name in ('line', 'state'):
        np.testing.assert_array_equal(row[name][shared[probes]], old[name][old_shared[probes]])
    with TemporaryDirectory(prefix='tm-index-prior-', dir=ix.R / 'tmp') as folder:
        scratch = Path(folder)
        alerts = SimpleNamespace(ROOT=scratch, require=ix.require, hashfile=ix.hashfile,
                                 digest=ix.digest, draw=ix.draw)
        joint = SimpleNamespace(HERE=ix.P33, ROOT=scratch)
        with (patch.object(replay.boot.alerts, 'g', alerts), patch.object(replay.joint, 'g', joint),
              patch.object(replay.joint, 'ROOT', scratch), patch.object(points.point, 'SCRATCH', scratch),
              patch.dict(os.environ, TMPDIR=str(scratch))):
            replay.boot.alerts.prepare()
            replay.joint.prepare()
            for dataset in ix.DS:
                check_prior(dataset, previous, key, ix.previous.RISK_ID[source], features, axis,
                            row, shared[probes], old_shared[probes])


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--prior', action='store_true')
    args = parser.parse_args()
    if args.prior:
        prior()
    else:
        unittest.main(argv=[__file__], verbosity=2)
