"""Synthetic P47 index checks and bounded read-only historical witnesses."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import os
import unittest
from unittest.mock import patch

import numpy as np

import du_grid as u
import du_index as ix
import du_points as points
import du_replay as replay


def coordinates(level, line, state):
    return dict(u=np.asarray(level, np.uint16), line=np.asarray(line, np.uint8),
                state=np.asarray(state, np.uint16))


class DualScaleIndexTest(unittest.TestCase):
    def test_full_width_index_reopens_and_recovers_all_exact_scores(self):
        keys = ix.RISK
        jobs = [(key, 0, u.WIDTH) for key in keys]
        axis = np.array([-1., 0., 1., np.inf])
        axes = {key: axis for key in keys}
        rows = {key: coordinates([], [], []) for key in keys}
        rows[keys[0]] = coordinates([0, 0, 16, 111], [0, 0, 4, 7], [0, 2, 1, 2])
        rows[keys[-1]] = coordinates([2, 111], [1, 7], [1, 3])
        rng = np.random.default_rng(47)
        values = rng.choice(np.array([0., -0., .5, np.nextafter(.5, 1.), 1.]), (20, len(ix.COLUMNS)))
        seq = np.arange(len(values))[::-1]
        risks = rng.choice(axis[:-1], (len(keys), len(seq)))
        masks = rng.integers(0, 2, (len(seq), u.WIDTH), dtype=bool)
        masks[:, 16] = masks[:, 0]
        masks[:, 111] = ~masks[:, 0]
        dataset = ix.DS[0]
        cal = SimpleNamespace(sha256='cal')
        test = SimpleNamespace(sha256='test', products=['toy'])

        def product():
            return ix.fold.Product('toy', seq, 5, values, ix.fold.canonical(values), None, [], [], {})

        with TemporaryDirectory(prefix='du-index-unit-', dir=ix.R / 'tmp') as folder:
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
                report, arrays = ix.read_index(dataset, None)
            np.testing.assert_array_equal(arrays['offsets'], [0, *([4] * (len(keys) - 1)), 6])
            book, index = arrays['code00'], arrays['index'][0]
            occupied = index[len(ix.REF):]
            np.testing.assert_array_equal(occupied[arrays['owners'][arrays['slots']]], occupied)
            self.assertEqual(report['distinct'], len(arrays['owners']))
            before = np.unique(occupied).size
            rows[keys[-1]]['u'][-1] = 112
            with self.assertRaisesRegex(ValueError, 'point bounds'):
                positions(grid, jobs, 6)
            rows[keys[-1]]['u'][-1] = 2
            rows[keys[-1]]['line'][-1] = 1
            rows[keys[-1]]['state'][-1] = 1
            with self.assertRaisesRegex(ValueError, 'point order'):
                positions(grid, jobs, 6)
            rows[keys[-1]] = coordinates([2, 111], [1, 7], [1, 3])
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

    def test_overlap_mapping_requires_both_complete_state_sets(self):
        self.assertEqual(u.HISTORY_LINES, ((2, 0), (3, 1), (6, 6), (7, 7)))
        now = coordinates([4, 4, 4, 4, 5], [0, 0, 1, 6, 7], [1, 3, 6, 7, 8])
        old = coordinates([99, 99, 99, 99], [2, 2, 3, 6], [1, 3, 6, 7])
        self.assertEqual(list(replay.lane_mapping(now, old, 4, 99)),
                         [(slice(0, 2), slice(0, 2)), (slice(2, 3), slice(2, 3)),
                          (slice(3, 4), slice(3, 4)), (slice(4, 4), slice(4, 4))])
        old['state'][2] += 1
        with self.assertRaisesRegex(ValueError, 'historical states'):
            list(replay.lane_mapping(now, old, 4, 99))
        p39 = tuple(replay.historical_levels('P39', {'CP31': np.asarray(u.mixture.LEVELS)}))
        self.assertEqual({cut for _, cut, *_ in p39}, set(u.CP31) - {.47})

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


def history_samples(histories):
    rows, locations = [], {}
    for source, key in (('P34', 'MS0297'), ('P39', 'TM0148')):
        grid, reader = histories[source], replay.READERS[source]
        positions = {}
        for level, cut, old_level, first, stop in replay.historical_levels(source, grid[2]):
            if cut not in (.435, .44):
                continue
            job = key, first, stop
            row = reader.read(grid, job)
            j = reader.tasks(grid[2]).index(job)
            for old_line, line in u.HISTORY_LINES:
                lane = replay.lane_positions(row, old_level, old_line)
                if lane.start < lane.stop:
                    p = (lane.start + lane.stop - 1) // 2
                    evidence = {k: x[p] for k, x in row.items() if k.endswith(('_counts', '_rank', '_minimum'))}
                    rows.append((key, level, line, int(row['state'][p]), evidence))
                    positions.setdefault(j, []).append(p)
        ix.require(positions, 'complete historical fixture for ' + source)
        locations[source] = positions
    return rows, locations


def signed_values(dataset, locations, indexes, products, current, old_library):
    expected = {key: [] for key in replay.FIELDS}
    fields = ('index', 'offsets', 'slots', *(f'code{i:02d}' for i in range(len(products))))
    first = 0
    for source, module in indexes.items():
        rec, index = module.read_index(dataset, fields)
        old_products = replay.score_alignment(rec, old_library, dataset)
        selected = np.asarray([int(index['offsets'][j]) + p for j, row in locations[source].items() for p in row],
                              dtype=np.uint32)
        stop = first + len(selected)
        replay.compare_books(current, index, products, old_products, np.arange(first, stop, dtype=np.uint32),
                             selected, f'{dataset} {source} smoke')
        signed = replay.JointEvidence(dataset, replay.PREFIXES[source], module.tag(dataset), rec)
        for key, value in signed.read(index['slots'][selected]).items():
            expected[key].append(value)
        first = stop
    ix.require(first == current['index'].shape[1] - len(ix.REF), 'P47 smoke position coverage')
    return {key: np.concatenate(values) for key, values in expected.items()}


def compare_true(dataset, grid, score_receipt, rows, locations, mixture, original):
    with patch.object(ix, 'scan_receipt', return_value=score_receipt):
        _, _, _, parts, risks, masks = ix.library(dataset, grid)
    data = coordinates(*zip(*(row[1:4] for row in rows), strict=True))
    risks_in_order = np.asarray([ix.RISK_ID[row[0]] for row in rows])
    groups = [(j, grid[2][ix.RISK[j]], slice(a, b)) for j, a, b in ix.fold.runs(risks_in_order)]
    index = np.empty((len(parts), len(ix.REF) + len(rows)), dtype=np.uint32)
    full_codes, statics = [], []
    for part, out in zip(parts, index, strict=True):
        static, probes = ix.index_product(part, risks, masks, groups, data, out)
        statics.append(static)
        codes = part.codes()
        full_codes.append(codes)
        np.testing.assert_array_equal(part.recover(codes[static]).view(np.uint64),
                                      part.values[:, ix.STATIC_COLUMNS].view(np.uint64))
        for ids, signal, threshold, eligible, (low, upper, background) in probes:
            arm = np.where(signal[None, :] < threshold[:, None], low, np.where(eligible, upper, background))
            np.testing.assert_array_equal(part.recover(codes[ids]).T.view(np.uint64),
                                          part.values[np.arange(len(part.seq)), arm].view(np.uint64))
    tables = tuple(np.empty((len(code), len(points.point.DETAIL))) for code in full_codes)
    points.point.fill(dataset, parts, full_codes, tables, 2, False)
    den = u.h.hf.DEN[dataset]
    _, controls = points.point.refs(tables, index, den, dataset != u.K)
    fields = [[row[4][dataset + '_' + key] for row in rows] for key in ('counts', 'rank')]
    native = np.stack([row[4][dataset + '_minimum'] for row in rows]) if controls is not None else None
    columns = index[:, len(ix.REF):]
    delta = points.point.verify_cell(tables, columns, den, controls, *map(np.stack, fields), native, dataset)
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
    static_draws = replay.joint.gather(tables, np.stack(statics), den)
    ix.require(all(x.shape == (len(ix.STATIC), ix.draw.DRAWS) for x in static_draws), 'P47 static draws')
    actual = replay.joint.evaluate(columns, replay.joint.expand_ptr(tables), den, replay.joint.reference(controls))
    independent = ix.draw.compare_all(replay.joint.gather(tables, columns, den), controls, ix.REF)
    replay.same_joint(actual, dict(zip(replay.FIELDS, independent, strict=True)), 'Python witness')
    current = dict(index=index, **{f'code{i:02d}': code for i, code in enumerate(full_codes)})
    old_library = ix.surface.library(dataset, original)
    expected = signed_values(dataset, locations, {'P34': ix.surface, 'P39': mixture}, parts, current, old_library)
    replay.same_joint(actual, expected, 'signed historical witness')
    print('P47 historical smoke', dataset, 'positions', len(rows), 'max native difference', max(delta),
          'paired draws', ix.draw.REPS, flush=True)


def real():
    ix.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU only')
    ix.install()
    u.verify_archive()
    import tm_index as mixture
    original, tails = u.histories()
    data = u.prepare((original, tails))
    histories = dict(P34=original, P39=tails)
    rows, locations = history_samples(histories)
    axes = {key: (tails if key in u.TAILS else original)[2][key] for key in ix.RISK}
    for phase, dataset in u.SPLITS:
        axes[f'masks-{phase}-{dataset}'] = data.masks[phase, dataset]
        for j, key in enumerate(ix.RISK):
            axes[f'{key}-{phase}-{dataset}'] = data.risk[phase, dataset][j]
    grid = original[0], original[1], axes
    score_receipt = original[0], original[1], ix.load(original[0] / 'inputs.json')
    with TemporaryDirectory(prefix='du-index-replay-', dir=ix.R / 'tmp') as folder:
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
                compare_true(dataset, grid, score_receipt, rows, locations, mixture, original)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--prior', action='store_true')
    args = parser.parse_args()
    if args.prior:
        real()
    else:
        unittest.main(argv=[__file__], verbosity=2)
