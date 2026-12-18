"""Synthetic P53 index checks and bounded read-only historical witnesses."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import os
import unittest
from unittest.mock import patch

import numpy as np

import ns_grid as u
import ns_index as ix
import ns_points as points
import ns_replay as replay


def coordinates(level, line, state):
    return dict(u=np.asarray(level, np.uint16), line=np.asarray(line, np.uint8),
                state=np.asarray(state, np.uint16))


class NormalSwitchIndexTest(unittest.TestCase):
    def test_full_width_index_reopens_and_recovers_all_exact_scores(self):
        keys = ix.RISK
        jobs = [(key, 0, u.WIDTH) for key in keys]
        axis = np.array([-1., 0., 1., np.inf])
        axes = {key: axis for key in keys}
        rows = {key: coordinates([], [], []) for key in keys}
        rows[keys[0]] = coordinates([0, 0, 4, 7], [0, 0, 129, 253], [0, 2, 1, 2])
        rows[keys[-1]] = coordinates([2, 7], [1, 253], [1, 3])
        rng = np.random.default_rng(47)
        values = rng.choice(np.array([0., -0., .5, np.nextafter(.5, 1.), 1.]), (20, len(ix.COLUMNS)))
        seq = np.arange(len(values))[::-1]
        risks = rng.choice(axis[:-1], (len(keys), len(seq)))
        masks = rng.integers(0, 2, (len(seq), u.WIDTH), dtype=bool)
        masks[:, 4] = masks[:, 0]
        masks[:, 7] = ~masks[:, 0]
        dataset = ix.DS[0]
        cal = SimpleNamespace(sha256='cal')
        test = SimpleNamespace(sha256='test', products=['toy'])

        def product():
            return ix.fold.Product('toy', seq, 5, values, ix.fold.canonical(values), None, [], [], {})

        with TemporaryDirectory(prefix='ns-index-unit-', dir=ix.R / 'tmp') as folder:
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
            fixture = dict(scan=scan, R=scratch, allocate=allocate, run_dir=lambda _: path,
                           check=lambda grid=None: 'scratch', positions=positions,
                           library=lambda *_: (cal, test, [], (product(),), risks, masks))
            with patch.dict(ix.build.__globals__, fixture), patch.object(u, 'STATE_COUNT', len(axis)):
                ix.build(dataset, False)
                ix.build(dataset, True)
                report, arrays = ix.read_index(dataset, None)
            np.testing.assert_array_equal(arrays['offsets'], [0, *([4] * (len(keys) - 1)), 6])
            book, index = arrays['code00'], arrays['index'][0]
            occupied = index[len(ix.REF):]
            np.testing.assert_array_equal(occupied[arrays['owners'][arrays['slots']]], occupied)
            self.assertEqual(report['distinct'], len(arrays['owners']))
            before = np.unique(occupied).size
            rows[keys[-1]]['u'][-1] = 8
            with self.assertRaisesRegex(ValueError, 'point bounds'):
                positions(grid, jobs, 6)
            rows[keys[-1]]['u'][-1] = 2
            rows[keys[-1]]['line'][-1] = 1
            rows[keys[-1]]['state'][-1] = 1
            with self.assertRaisesRegex(ValueError, 'point order'):
                positions(grid, jobs, 6)
            rows[keys[-1]] = coordinates([2, 7], [1, 253], [1, 3])
            for k, (key, level, line, state) in enumerate(
                    (key, int(c), int(l), int(s)) for key in keys
                    for c, l, s in zip(*rows[key].values(), strict=True)):
                low, upper, background = ix.ACTIONS[line]
                arm = np.where(risks[ix.RISK_ID[key], seq] < axis[state], low,
                               np.where(masks[seq, level], upper, background))
                expected = values[np.arange(len(seq)), arm]
                actual = product().recover(book[[occupied[k]]]).ravel()
                np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))
            np.testing.assert_array_equal(product().recover(book[arrays['static'][0]]).view(np.uint64),
                                          values[:, ix.STATIC_COLUMNS].view(np.uint64))
            self.assertEqual(before, len(arrays['owners']))

    def test_every_native_position_and_single_deletion_margin_is_recomputed(self):
        dataset = ix.DS[0]
        jobs = [(key, 0, u.WIDTH) for key in ix.RISK[:3]]
        size = len(ix.REF) + 5
        rng = np.random.default_rng(471)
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

    def test_previous_cp31_and_action_coordinates_are_exact(self):
        before = replay.p49.u
        levels = replay.levels('P49', {before.CP: np.asarray(before.LEVELS)})
        self.assertEqual([current for current, _, _ in levels], list(range(7)))
        self.assertEqual([prior for _, prior, _ in levels], [2, 3, 5, 6, 7, 8, 10])
        self.assertEqual([cut for _, _, cut in levels], list(u.CP31[:-1]))
        self.assertEqual(replay.levels('P47', {}), tuple((i, i, v) for i, v in enumerate(u.CP31)))
        self.assertEqual(replay.action_lines('P47', replay.p47.u), ((0, 0), (2, 1), (4, 2), (6, 3)))
        for a, b in replay.action_lines('P49', before):
            self.assertIn(a, before.DEPLOYABLE_LINES)
            self.assertIn(b, (4, 5))
            self.assertEqual(before.TRIPLES[a], u.TRIPLES[b])

    def test_history_keeps_multiplicity_and_requires_both_complete_sets(self):
        now = coordinates([4, 4, 4, 4, 5], [4, 4, 4, 5, 253], [1, 2, 3, 4, 4])
        old = coordinates([7, 7, 7], [9, 9, 10], [3, 6, 8])
        selected = np.asarray([0, 3, 3, 6, 8, 10])
        left, right = replay.lane_mapping(now, old, 4, 7, 9, 4, selected, 'fixture')
        self.assertEqual(left, slice(0, 3))
        np.testing.assert_array_equal(right, [0, 0, 1])
        now['state'][2] = 4
        with self.assertRaisesRegex(ValueError, 'complete coordinates'):
            replay.lane_mapping(now, old, 4, 7, 9, 4, selected, 'fixture')

    def test_every_joint_field_matters_and_workers_remain_private(self):
        self.assertIsNot(replay.boot, replay.previous.boot)
        self.assertIsNot(replay.boot.alerts, replay.previous.boot.alerts)
        self.assertIsNot(replay.joint, replay.previous.joint)
        self.assertIs(replay.joint.boot, replay.boot)
        values = dict(counts=np.zeros((2, 8), dtype=np.int16), against=np.zeros((2, 24), dtype=np.int16),
                      mask=np.zeros((2, 250), dtype=np.uint8))
        for key in replay.FIELDS:
            wrong = values[key].copy()
            wrong[-1, -1] = 1
            with self.assertRaisesRegex(ValueError, 'paired overlap ' + key):
                replay.same_joint(values, {**values, key: wrong}, 'fixture')


def samples(dataset, source, index, older, grid):
    """Select complete points at the exact P53 gates from each signed archive."""
    points_by_risk, locations = [], []
    record, _ = index.read_index(dataset, ())
    fields = ('index', 'offsets', 'slots', 'static', *(f'code{i:02d}' for i in range(len(record['categories']))))
    record, old = index.read_index(dataset, fields)
    jobs = index.scan.tasks()
    levels = replay.levels(source, older[2])
    chosen_levels = levels if source == 'P49' else [row for row in levels if row[0] in (0, 3, 6)]
    action_lines = replay.action_lines(source, index.u)
    native_fields = replay.native_fields(dataset)
    for j, job in enumerate(jobs):
        risk = job[0]
        selected = replay.previous.old_states(u.AXIS, older[2][risk])
        replay.input_routes(dataset, source, risk, u.AXIS, selected, grid[2], older[2], levels)
        book = index.scan.read(older, job, (*replay.COORDINATES, *native_fields))
        for level, old_level, _ in chosen_levels:
            for old_line, line in action_lines:
                lane = replay.lane_positions(book, old_level, old_line)
                old_complete = book['state'][lane]
                full = np.flatnonzero(np.isin(selected, old_complete))
                for state in full[:1]:
                    pos = lane.start + np.searchsorted(old_complete, selected[state])
                    points_by_risk.append((risk, level, line, state, [book[key][pos] for key in native_fields]))
                    locations.append(int(old['offsets'][j]) + pos)
        if len(points_by_risk) >= 8:
            break
    ix.require(source == 'P49' or points_by_risk, f'P53 {source} smoke has complete positions')
    prior_library = index.library(dataset, older, signals=False)
    products = replay.previous.previous.score_alignment(record, prior_library, dataset)
    ancestry = replay.JointEvidence(dataset, index.u.TAG, index.tag(dataset), record)
    return points_by_risk, np.asarray(locations, dtype=np.uint32), old, products, ancestry


def real(dataset):
    """Replay sampled P47 and P49 points in temporary P53 score books."""
    ix.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU only')
    ix.install()
    p47 = u.histories()
    data = u.prepare(p47)
    axes = {risk: u.AXIS for risk in ix.RISK}
    for phase in ('cal', 'test'):
        suffix = f'{phase}-{dataset}'
        axes[f'CP31-{suffix}'] = data.concentration[phase, dataset]['CP31']
        axes[f'masks-{suffix}'] = data.masks[phase, dataset]
        for j, risk in enumerate(ix.RISK):
            axes[f'{risk}-{suffix}'] = data.risk[phase, dataset][j]
    grid = p47[:2] + (axes,)
    old = {'P47': (replay.p47, p47), 'P49': (replay.p49, replay.p49.scan.open_grid())}
    stages = {source: samples(dataset, source, index, archive, grid) for source, (index, archive) in old.items()}
    rows = sorted((item for selection, *_ in stages.values() for item in selection),
                  key=lambda x: (ix.RISK_ID[x[0]], *x[1:4]))
    location = {tuple(row[:4]): n for n, row in enumerate(rows)}
    ix.require(len(location) == len(rows), 'P53 unique sampled coordinates')
    score_receipt = p47[0], p47[1], u.load(p47[0] / 'inputs.json')
    library = ix.bind(ix.library, dict(ix.library.__globals__, scan_receipt=lambda _: score_receipt))
    _, _, _, parts, risks, masks = library(dataset, grid)
    coords = coordinates(*zip(*(row[1:4] for row in rows), strict=True))
    order = np.asarray([ix.RISK_ID[row[0]] for row in rows])
    groups = [(j, u.AXIS, slice(a, b)) for j, a, b in ix.fold.runs(order)]
    index = np.empty((len(parts), len(ix.REF) + len(rows)), dtype=np.uint32)
    full_codes, statics = [], []
    for part, out in zip(parts, index, strict=True):
        static, _ = ix.index_product(part, risks, masks, groups, coords, out)
        statics.append(static)
        full_codes.append(part.codes())
    statics = np.stack(statics)
    current = dict(index=index, static=statics, **{f'code{i:02d}': code for i, code in enumerate(full_codes)})
    with TemporaryDirectory(prefix='ns-index-smoke-', dir=ix.R / 'tmp') as folder:
        scratch = Path(folder)
        alerts = SimpleNamespace(ROOT=scratch, hashfile=ix.hashfile, require=ix.require, digest=ix.digest,
                                 draw=ix.draw)
        joint = SimpleNamespace(HERE=ix.P33, ROOT=scratch)
        with (patch.object(replay.boot.alerts, 'g', alerts), patch.object(replay.joint, 'g', joint),
              patch.object(replay.joint, 'ROOT', scratch), patch.object(points.point, 'SCRATCH', scratch),
              patch.dict(os.environ, TMPDIR=str(scratch))):
            replay.boot.alerts.prepare()
            replay.joint.prepare()
            den = u.h.hf.DEN[dataset]
            point_tables = tuple(np.empty((len(code), len(points.point.DETAIL))) for code in full_codes)
            points.point.fill(dataset, parts, full_codes, point_tables, 2, False)
            _, controls = points.point.refs(point_tables, index, den, dataset != u.K)
            native = list(map(np.stack, zip(*(row[4] for row in rows), strict=True)))
            delta = points.point.verify_cell(point_tables, index[:, len(ix.REF):], den, controls,
                                             *native[:2], native[2] if len(native) == 3 else None, dataset)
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
            static = replay.joint.gather(tables, statics, den)
            ix.require(all(x.shape == (len(ix.STATIC), ix.draw.DRAWS) for x in static), 'P53 six static draws')
            actual = replay.joint.evaluate(index[:, len(ix.REF):], replay.joint.expand_ptr(tables),
                                           den, replay.joint.reference(controls))
    for source, (cases, b, older, older_products, signed) in stages.items():
        a = np.asarray([location[tuple(row[:4])] for row in cases], dtype=np.uint32)
        replay.compare_books(current, older, parts, older_products, a, b, f'P53 {source} smoke')
        replay.previous.compare_static(current, older, parts, older_products, f'P53 {source} {dataset}')
        replay.compare_endpoints(parts, older_products, old[source][0].u, source, dataset)
        replay.same_joint({key: value[a] for key, value in actual.items()},
                          signed.read(older['slots'][b]), f'P53 {source} smoke')
        print('P53', source, 'smoke', dataset, 'positions', len(a), 'max native delta', max(delta),
              'paired draws', ix.draw.REPS, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--prior', choices=ix.DS)
    args = parser.parse_args()
    if args.prior:
        real(args.prior)
    else:
        unittest.main(argv=[__file__], verbosity=2)
