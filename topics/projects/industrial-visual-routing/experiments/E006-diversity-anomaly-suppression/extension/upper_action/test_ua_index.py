"""P45 index and signed historical witnesses, with all writes confined to scratch."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import os
import unittest
from unittest.mock import patch

import numpy as np

import ua_grid as u
import ua_index as ix
import ua_points as points
import ua_replay as replay
import ua_probe

CUT = .435


def coordinates(level, line, state):
    return dict(u=np.asarray(level, np.uint16), line=np.asarray(line, np.uint8),
                state=np.asarray(state, np.uint16))


class UpperActionIndexTest(unittest.TestCase):
    def test_full_width_sparse_index_reopens_and_verifies_bitwise(self):
        keys = ix.RISK[0], ix.RISK[1], ix.RISK[-1]
        jobs = [(key, 0, u.WIDTH) for key in keys]
        levels = np.asarray(ix.LEVELS)
        axes = {keys[0]: np.array([-1., 0., np.inf]), keys[1]: np.array([2., np.inf]),
                keys[2]: np.array([-1., 0., 1., np.inf]), ix.CP: levels}
        rows = {keys[0]: coordinates([0, 0], [0, 24], [0, 2]), keys[1]: coordinates([], [], []),
                keys[2]: coordinates([0, 14], [102, 159], [1, 3])}
        rng = np.random.default_rng(45)
        values = rng.choice(np.array([0., -0., .5, np.nextafter(.5, 1.), 1.]), (20, len(ix.COLUMNS)))
        seq = np.arange(len(values))[::-1]
        risk = np.zeros((len(ix.RISK), len(seq)), np.float64)
        risk[0] = rng.choice([-1., 0.], len(seq))
        risk[-1] = rng.choice([-1., 0., 1.], len(seq))
        cp = rng.choice([.35, CUT, .7], len(seq))
        dataset = ix.DS[0]
        cal = SimpleNamespace(sha256='cal')
        test = SimpleNamespace(sha256='test', products=['toy'])

        def product():
            return ix.fold.Product('toy', seq, 5, values, ix.fold.canonical(values), None, [], [], {})

        with TemporaryDirectory(prefix='ua-index-unit-', dir=ix.R / 'tmp') as folder:
            scratch = Path(folder)
            (scratch / 'tmp').mkdir()
            base, path = scratch / 'scan', scratch / 'index'
            grid = base, {'counts': {ix.TARGET: 4}}, axes

            def allocate(tag, parents, **scope):
                self.assertEqual((tag, parents, scope['dataset']), (ix.tag(dataset), [base.name], dataset))
                path.mkdir()
                (path / 'config.json').write_text('{}')
                return path

            scan = SimpleNamespace(open_grid=lambda: grid, tasks=lambda: jobs, name=ix.scan.name,
                                   read=lambda _, job, fields: {key: rows[job[0]][key] for key in fields})
            positions = ix.bind(ix.positions, dict(ix.positions.__globals__, scan=scan))
            slices = ix.bind(ix.slices, dict(ix.slices.__globals__, scan=scan))
            namespace = dict(ix._index, scan=scan, R=scratch, allocate=allocate,
                             run_dir=lambda _: path, check=lambda grid=None: 'scratch', positions=positions,
                             slices=slices, library=lambda *_: (cal, test, [], (product(),), risk, cp))
            build = ix.bind(ix.build, namespace)
            read = ix.bind(ix.read_index, namespace)
            build(dataset, False)
            build(dataset, True)
            record, arrays = read(dataset, ('index', 'offsets', 'owners', 'slots', 'code00'))
            np.testing.assert_array_equal(arrays['offsets'], [0, 2, 2, 4])
            index, code = arrays['index'][0], arrays['code00']
            np.testing.assert_array_equal(index[len(ix.REF) + arrays['owners'][arrays['slots']]],
                                          index[len(ix.REF):])
            for key, first in ((keys[0], 0), (keys[2], 2)):
                for k, (level, line, state) in enumerate(zip(*rows[key].values(), strict=True)):
                    low, upper, other = ix.ACTIONS[line]
                    arm = np.where(risk[ix.RISK_ID[key], seq] < axes[key][state], low,
                                   np.where(cp[seq] >= levels[level], upper, other))
                    expected = values[np.arange(len(seq)), arm]
                    actual = product().recover(code[index[len(ix.REF) + first + k]:][:1]).ravel()
                    np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))
            self.assertEqual(record['distinct'], len(arrays['owners']))
            rows[keys[-1]]['line'][-1] = 160
            with self.assertRaisesRegex(ValueError, 'point bounds'):
                positions(grid, jobs, 4)
            rows[keys[-1]]['line'][-1] = 159
            rows[keys[-1]]['line'][0] = 159
            rows[keys[-1]]['u'][0] = 14
            rows[keys[-1]]['state'][0] = 3
            with self.assertRaisesRegex(ValueError, 'point order'):
                positions(grid, jobs, 4)

    def test_every_native_position_and_omission_margin_is_recomputed(self):
        dataset = ix.DS[0]
        jobs = [(key, 0, u.WIDTH) for key in ix.RISK[:3]]
        size = len(ix.REF) + 5
        rng = np.random.default_rng(451)
        tables = tuple(rng.integers(0, 8, (size, len(points.point.DETAIL))).astype(np.float64)
                       for _ in range(3))
        index = np.broadcast_to(np.arange(size, dtype=np.uint32), (len(tables), size))
        offsets = np.asarray([0, 2, 2, 5], np.int64)
        den = u.hf.DEN[dataset]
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
        data = dict(index=index, offsets=offsets)
        original, error = verify(dataset, tables, data, grid)
        np.testing.assert_array_equal(original, reference)
        np.testing.assert_array_equal(error, np.zeros(16))
        native[jobs[-1][0]][dataset + '_minimum'][2, 1] += 1
        with self.assertRaisesRegex(ValueError, 'omission mismatch'):
            verify(dataset, tables, data, grid)

    def test_overlap_mapping_requires_identical_complete_state_sets(self):
        self.assertEqual(u.HISTORY_LINES, ((2, 24), (3, 25), (6, 102), (7, 103)))
        now = coordinates([4, 4, 4, 4, 4], [24, 24, 25, 102, 159], [1, 3, 6, 7, 8])
        old = coordinates([99, 99, 99, 99], [2, 2, 3, 6], [1, 3, 6, 7])
        self.assertEqual(list(replay.lane_mapping(now, old, 4, 99)),
                         [(slice(0, 2), slice(0, 2)), (slice(2, 3), slice(2, 3)),
                          (slice(3, 4), slice(3, 4)), (slice(4, 4), slice(4, 4))])
        old['state'][2] += 1
        with self.assertRaisesRegex(ValueError, 'history states'):
            list(replay.lane_mapping(now, old, 4, 99))

    def test_every_joint_field_matters_and_native_stages_are_private(self):
        import te_bootstrap
        import te_joint
        self.assertIsNot(replay.boot, te_bootstrap)
        self.assertIsNot(replay.boot.alerts, te_bootstrap.alerts)
        self.assertIsNot(replay.joint, te_joint)
        self.assertIs(replay.joint.boot, replay.boot)
        values = dict(counts=np.zeros((2, 8), dtype=np.int16), against=np.zeros((2, 24), dtype=np.int16),
                      mask=np.zeros((2, 250), dtype=np.uint8))
        for key in replay.FIELDS:
            wrong = values[key].copy()
            wrong[-1, -1] = 1
            with self.assertRaisesRegex(ValueError, 'paired overlap ' + key):
                replay.same_joint(values, {**values, key: wrong}, 'fixture')


def history_samples():
    """Select small witnesses from every history without creating a P45 scan."""
    original, tails = u.histories()
    rows, positions = [], {}
    for source, risk, grid, reader in (('P34', 'MS0297', original, u.surface),
                                       ('P39', 'TM0148', tails, u.weighted)):
        level = int(np.searchsorted(grid[2][ix.CP], CUT))
        first = 0 if source == 'P39' else level // u.h.BATCH * u.h.BATCH
        width = u.WIDTH if source == 'P39' else u.h.BATCH
        job = risk, first, min(first + width, len(grid[2][ix.CP]))
        row = reader.read(grid, job)
        j = reader.tasks(grid[2]).index(job)
        locations = []
        for old_line, new_line in u.HISTORY_LINES:
            select = replay.lane_positions(row, level, old_line)
            if select.start < select.stop:
                for p in np.unique(np.linspace(select.start, select.stop - 1, 2, dtype=int)):
                    rows.append((risk, new_line, int(row['state'][p]), {k: row[k][p]
                               for k in ua_probe.POINT if k.endswith(('_counts', '_rank', '_minimum'))}))
                    locations.append(int(p))
        ix.require(locations, 'complete historical smoke points ' + source)
        positions[source] = j, locations
    cube_points = ua_probe.cube_proofs()
    line = u.TRIPLES.index(ua_probe.CUBE_ACTION)
    for (risk, cut), entries in cube_points.items():
        ix.require(cut == CUT, 'P40 smoke CP31')
        for t, fields in entries:
            z = int(np.searchsorted(original[2][risk], t))
            rows.append((risk, line, z, fields))
    return (original, tails), rows, positions


def expected_history(dataset, positions, cube, surface, mixture):
    expected = {key: [] for key in replay.FIELDS}
    for source, module in (('P34', surface), ('P39', mixture), ('P40', cube)):
        requested = ('offsets', 'slots', 'full') if source == 'P40' else ('offsets', 'slots')
        rec, index = module.read_index(dataset, requested)
        if source == 'P40':
            action = np.asarray([[cube.fc_scan.f.ENDPOINT[arm] for arm in ua_probe.CUBE_ACTION]], np.uint16)
            cell, = cube.fc_scan.positions(action)
            selected = []
            for risk, t, cut in ua_probe.CUBE_CASES:
                gate = cube.GATES.index((cube.fc_scan.f.RISKS.index(risk), t, cut))
                a, b = index['offsets'][gate:gate + 2]
                p = int(np.searchsorted(index['full'][a:b], cell)) + a
                ix.require(p < b and index['full'][p] == cell, 'signed P40 lambda-16 position')
                selected.append(p)
        else:
            j, points = positions[source]
            selected = index['offsets'][j] + np.asarray(points)
        prefix = {'P34': 'surface', 'P39': 'mixture', 'P40': 'cube'}[source]
        signed = replay.JointEvidence(dataset, prefix, module.tag(dataset), rec)
        for key, value in signed.read(index['slots'][selected]).items():
            expected[key].append(value)
    return {key: np.concatenate(values) for key, values in expected.items()}


def compare_true(dataset, grid, score_receipt, rows, locations, cube, mixture):
    with patch.object(ix, 'scan_receipt', return_value=score_receipt):
        _, _, _, parts, risk, cp = ix.library(dataset, grid)
    index = np.empty((len(parts), len(ix.REF) + len(rows)), dtype=np.uint32)
    full_codes = []
    for part, out in zip(parts, index, strict=True):
        out[:len(ix.REF)] = [part.register(row) for row in part.reps[:len(ix.REF)]]
        for j, (key, line, state, _) in enumerate(rows, len(ix.REF)):
            threshold = grid[2][key][state]
            low, upper, other = ix.ACTIONS[line]
            signal = risk[ix.RISK_ID[key], part.seq]
            chosen = np.where(signal < threshold, low, np.where(cp[part.seq] >= CUT, upper, other))
            codes = ix.surface.local_codes(part, ix.ACTIONS[line], signal, cp[part.seq], grid[2][key],
                                           np.asarray(ix.LEVELS), np.asarray([ix.LEVELS.index(CUT)]),
                                           np.asarray([state]))
            out[j], = codes
            actual = part.recover(part.codes()[codes]).ravel()
            np.testing.assert_array_equal(actual.view(np.uint64),
                                          part.values[np.arange(len(part.seq)), chosen].view(np.uint64))
        full_codes.append(part.codes())
    tables = tuple(np.empty((len(code), len(points.point.DETAIL))) for code in full_codes)
    points.point.fill(dataset, parts, full_codes, tables, 2, False)
    den = u.hf.DEN[dataset]
    _, controls = points.point.refs(tables, index, den, dataset != u.K)
    fields = [[row[3][dataset + '_' + key] for row in rows] for key in ('counts', 'rank')]
    native = np.stack([row[3][dataset + '_minimum'] for row in rows]) if controls is not None else None
    columns = index[:, len(ix.REF):]
    difference = points.point.verify_cell(tables, columns, den, controls, *map(np.stack, fields), native, dataset)
    states = ix.draw.state_order(parts)
    alerts, precision = replay.boot.alerts, replay.boot.precision
    weights = [alerts.weights(part, state) for part, state in zip(parts, states, strict=True)]
    tables = [[(precision.compute(part, code, w[1]) if dataset == u.K else alerts.compute(part, code, w))]
              for part, code, w in zip(parts, full_codes, weights, strict=True)]
    den = np.stack([w[3] for w in weights])
    controls = replay.joint.gather(tables, index[:, :len(ix.REF)], den)
    frozen = ix.draw.reference(dataset, ix.REF)
    for actual, k in zip(controls, ([4] if dataset == u.K else [0, 1, 3]), strict=True):
        np.testing.assert_array_equal(actual, frozen[k].T)
    actual = replay.joint.evaluate(columns, replay.joint.expand_ptr(tables), den, replay.joint.reference(controls))
    independent = ix.draw.compare_all(replay.joint.gather(tables, columns, den), controls, ix.REF)
    replay.same_joint(actual, dict(zip(replay.FIELDS, independent, strict=True)), 'Python witness')
    replay.same_joint(actual, expected_history(dataset, locations, cube, ix.surface, mixture), 'signed witness')
    print('P45 historical smoke', dataset, 'positions', len(rows), 'max native difference', max(difference),
          'paired draws', ix.draw.REPS, flush=True)


def real():
    ix.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU only')
    ix.install()
    u.score_source()
    import fc_index as cube
    import tm_index as mixture

    (original, tails), rows, locations = history_samples()
    axes = {ix.CP: np.asarray(ix.LEVELS)}
    for risk in ix.RISK:
        historic = (tails if risk in u.TAILS else original)[2]
        axes[risk] = historic[risk]
        for phase, dataset in u.SPLITS:
            axes[f'{risk}-{phase}-{dataset}'] = historic[f'{risk}-{phase}-{dataset}']
            axes[f'{ix.CP}-{phase}-{dataset}'] = historic[f'{ix.CP}-{phase}-{dataset}']
    grid = original[0], original[1], axes
    source = original[0], original[1], ix.load(original[0] / 'inputs.json')
    with TemporaryDirectory(prefix='ua-index-replay-', dir=ix.R / 'tmp') as folder:
        scratch = Path(folder)
        alerts = SimpleNamespace(ROOT=scratch, hashfile=ix.hashfile, require=ix.require, digest=ix.digest,
                                 draw=ix.draw)
        joint = SimpleNamespace(HERE=ix.P33, ROOT=scratch)
        with (patch.object(replay.boot.alerts, 'g', alerts), patch.object(replay.joint, 'g', joint),
              patch.object(replay.joint, 'ROOT', scratch), patch.object(points.point, 'SCRATCH', scratch),
              patch.dict(os.environ, TMPDIR=str(scratch))):
            replay.boot.alerts.prepare()
            replay.joint.prepare()
            for dataset in ix.DS:
                compare_true(dataset, grid, source, rows, locations, cube, mixture)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--prior', action='store_true')
    args = parser.parse_args()
    if args.prior:
        real()
    else:
        unittest.main(argv=[__file__], verbosity=2)
