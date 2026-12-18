"""Synthetic P52 index checks and bounded read-only historical witnesses."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import os
import unittest
from unittest.mock import patch

import numpy as np

import cc_grid as u
import cc_index as ix
import cc_points as points
import cc_replay as replay


def coordinates(level, line, state):
    return dict(u=np.asarray(level, np.uint16), line=np.asarray(line, np.uint8),
                state=np.asarray(state, np.uint16))


class CoverageChoiceIndexTest(unittest.TestCase):
    def test_full_width_index_reopens_and_recovers_all_exact_scores(self):
        keys = ix.RISK
        jobs = [(key, 0, u.WIDTH) for key in keys]
        axis = np.array([-1., 0., 1., np.inf])
        axes = {key: axis for key in keys}
        rows = {key: coordinates([], [], []) for key in keys}
        rows[keys[0]] = coordinates([0, 0, 4, 7], [0, 0, 129, 255], [0, 2, 1, 2])
        rows[keys[-1]] = coordinates([2, 7], [1, 255], [1, 3])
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

        with TemporaryDirectory(prefix='cc-index-unit-', dir=ix.R / 'tmp') as folder:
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
            with (patch.multiple(ix, scan=scan, R=scratch, allocate=allocate, run_dir=lambda _: path,
                                check=lambda grid=None: 'scratch', positions=positions,
                                library=lambda *_: (cal, test, [], (product(),), risks, masks)),
                  patch.object(u, 'STATE_COUNT', len(axis))):
                ix.build(dataset, False)
                ix.build(dataset, True)
                reopen = ix.bind(ix.read_index, dict(ix.read_index.__globals__, run_dir=ix.run_dir,
                                                    check=ix.check))
                report, arrays = reopen(dataset, None)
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
            rows[keys[-1]] = coordinates([2, 7], [1, 255], [1, 3])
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

    def test_overlap_keeps_multiplicity_and_requires_both_complete_sets(self):
        self.assertEqual(u.HISTORY_LINES, ((0, 0), (2, 1), (4, 128), (6, 129)))
        now = coordinates([4, 4, 4, 4, 5], [0, 0, 0, 1, 129], [1, 2, 3, 4, 4])
        old = coordinates([4, 4, 4], [0, 0, 2], [3, 6, 8])
        selected = np.asarray([0, 3, 3, 6, 8, 10])
        left, right = replay.lane_mapping(now, old, 4, 0, 0, selected, 'fixture')
        self.assertEqual(left, slice(0, 3))
        np.testing.assert_array_equal(right, [0, 0, 1])
        for states in ([1, 3, 4], [1, 2, 4]):
            changed = coordinates([4, 4, 4, 4, 5], [0, 0, 0, 1, 129], [*states, 4, 4])
            with self.assertRaisesRegex(ValueError, 'complete coordinates'):
                replay.lane_mapping(changed, old, 4, 0, 0, selected, 'fixture')
        a = dict(change=np.array([0, 765, 767]), decisions=np.array([0, 1, 3]),
                 conditions=np.array([0, 128, 512]))
        observed = replay.decisions(a, 0, 255, np.arange(3), 3, 256)
        self.assertEqual([x.tolist() for x in observed], [[1, 1, 3], [128, 128, 512]])

    def test_every_joint_field_matters_and_mutable_workers_remain_private(self):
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

    def test_history_threshold_ties_require_exact_risk_and_mask_routes(self):
        dataset, risk = ix.DS[0], ix.RISK[0]
        axis = np.array([-1e9, .4, .5, .6, 1.0, np.inf])
        earlier = np.array([.1, .7, 1.0, np.inf])
        with patch.object(u, 'STATE_COUNT', len(axis)), patch.object(replay.old_index.u, 'STATE_COUNT', len(earlier)):
            selected = replay.old_states(axis, earlier)
        np.testing.assert_array_equal(selected, [0, 1, 1, 1, 2, 3])
        old, new = {risk: earlier}, {risk: axis}
        cp = np.array([.4, .435, np.nextafter(.44, 0.), .45, .47])
        raw = np.array([.1, .7, .7, .7, 1.])
        for split in ('cal', 'test'):
            suffix = f'{split}-{dataset}'
            old[f'CP31-{suffix}'] = new[f'CP31-{suffix}'] = cp
            old[f'masks-{suffix}'] = new[f'masks-{suffix}'] = cp[:, None] >= np.asarray(u.CP31)[None, :]
            new[f'{risk}-{suffix}'] = axis[np.searchsorted(axis, raw, side='right') - 1]
            old[f'{risk}-{suffix}'] = raw
        self.assertEqual(replay.input_routes(dataset, risk, axis, selected, new, old), 10)
        new[f'{risk}-test-{dataset}'][-1] = .6
        with self.assertRaisesRegex(ValueError, 'risk routes'):
            replay.input_routes(dataset, risk, axis, selected, new, old)
        new[f'{risk}-test-{dataset}'][-1] = 1.
        new[f'masks-test-{dataset}'] = ~new[f'masks-test-{dataset}']
        with self.assertRaisesRegex(ValueError, 'CP31 routes'):
            replay.input_routes(dataset, risk, axis, selected, new, old)


def real(dataset):
    """Rebuild a bounded score witness from P52 features and signed P47 outputs."""
    ix.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU only')
    ix.install()
    older = u.histories()
    axes = {risk: u.AXIS for risk in ix.RISK}
    data = u.prepare(older)
    for phase, library in u.SPLITS:
        if library != dataset:
            continue
        suffix = f'{phase}-{dataset}'
        axes[f'CP31-{suffix}'] = data.concentration[phase, dataset]['CP31']
        axes[f'masks-{suffix}'] = data.masks[phase, dataset]
        for j, risk in enumerate(ix.RISK):
            axes[f'{risk}-{suffix}'] = data.risk[phase, dataset][j]
    rows, locations = [], []
    new_grid = older[:2] + (axes,)
    old_rec, _ = replay.old_index.read_index(dataset, ())
    fields = ('index', 'offsets', 'slots', 'static', *(f'code{i:02d}' for i in range(len(old_rec['categories']))))
    old_rec, old = replay.old_index.read_index(dataset, fields)
    old_products = replay.previous.score_alignment(
        old_rec, replay.old_index.library(dataset, older, signals=False), dataset)
    jobs = replay.old_index.scan.tasks()
    read_fields = (*replay.COORDINATES, *replay.native_fields(dataset))
    for j in (0, len(jobs) - 1):
        risk = jobs[j][0]
        selected = replay.old_states(u.AXIS, older[2][risk])
        replay.input_routes(dataset, risk, u.AXIS, selected, axes, older[2])
        book = replay.old_index.scan.read(older, jobs[j], read_fields)
        for level in (0, 5, 7):
            for old_line, new_line in u.HISTORY_LINES:
                lane = replay.lane_positions(book, level, old_line)
                old_complete = book['state'][lane]
                full = np.flatnonzero(np.isin(selected, old_complete))
                for state in full[:1]:
                    position = lane.start + np.searchsorted(old_complete, selected[state])
                    rows.append((risk, level, new_line, state,
                                 {key: book[key][position] for key in replay.native_fields(dataset)}))
                    locations.append(int(old['offsets'][j]) + position)
    ix.require(rows, 'P52 smoke has complete positions')
    score_receipt = older[0], older[1], u.load(older[0] / 'inputs.json')
    library = ix.bind(ix.library, dict(ix.library.__globals__, scan_receipt=lambda _: score_receipt))
    _, _, _, parts, risks, masks = library(dataset, new_grid)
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
    a, b = np.arange(len(rows), dtype=np.uint32), np.asarray(locations, dtype=np.uint32)
    replay.compare_books(current, old, parts, old_products, a, b, 'P52 smoke')
    replay.compare_static(current, old, parts, old_products, dataset)
    with TemporaryDirectory(prefix='cc-index-smoke-', dir=ix.R / 'tmp') as folder:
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
            native = [np.stack([row[4][field] for row in rows]) for field in replay.native_fields(dataset)]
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
            ix.require(all(x.shape == (len(ix.STATIC), ix.draw.DRAWS) for x in static), 'P52 six static draws')
            actual = replay.joint.evaluate(index[:, len(ix.REF):], replay.joint.expand_ptr(tables),
                                           den, replay.joint.reference(controls))
    signed = replay.JointEvidence(dataset, u.base.TAG, replay.old_index.tag(dataset), old_rec)
    replay.same_joint(actual, signed.read(old['slots'][b]), 'P52 P47 smoke')
    print('P52 P47 smoke', dataset, 'positions', len(rows), 'max native delta', max(delta),
          'paired draws', ix.draw.REPS, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--prior', choices=ix.DS)
    args = parser.parse_args()
    if args.prior:
        real(args.prior)
    else:
        unittest.main(argv=[__file__], verbosity=2)
