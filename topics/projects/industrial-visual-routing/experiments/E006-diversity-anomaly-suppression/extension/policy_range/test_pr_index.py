"""P56 synthetic index checks and bounded read-only P47 witnesses."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import os
import sys
import unittest
from unittest.mock import patch

import numpy as np

import pr_grid as u
import pr_index as ix
import pr_points as points
import pr_replay as replay


def coordinates(level, line, state):
    return dict(u=np.asarray(level, np.uint16), line=np.asarray(line, np.uint8),
                state=np.asarray(state, np.uint16))


class PolicyRangeIndexTest(unittest.TestCase):
    def test_full_width_index_reopens_and_recovers_all_exact_scores(self):
        keys = ix.RISK
        jobs = [(key, 0, u.WIDTH) for key in keys]
        axis = np.array([-1., 0., 1., np.inf])
        axes = {key: axis for key in keys}
        rows = {key: coordinates([], [], []) for key in keys}
        rows[keys[0]] = coordinates([0, 0, 4, 7], [0, 0, 17, 31], [0, 2, 1, 2])
        rows[keys[-1]] = coordinates([2, 7], [1, 31], [1, 3])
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

        with TemporaryDirectory(prefix='pr-index-unit-', dir=ix.R / 'tmp') as folder:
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
            scope = dict(ix.build.__globals__, scan=scan, R=scratch, allocate=allocate, run_dir=lambda _: path,
                         check=lambda grid=None: 'scratch', positions=positions,
                         library=lambda *_: (cal, test, [], (product(),), risks, masks))
            build = ix.bind(ix.build, scope)
            reopen = ix.bind(ix.read_index, scope)
            with patch.object(u, 'STATE_COUNT', len(axis)):
                build(dataset, False)
                build(dataset, True)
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
            rows[keys[-1]] = coordinates([2, 7], [1, 31], [1, 3])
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

    def test_direct_fp64_witness_reaches_the_tail_of_a_long_lane(self):
        values = np.broadcast_to(np.arange(len(ix.COLUMNS), dtype=np.float64), (4, len(ix.COLUMNS))).copy()
        signal = np.asarray([2., 2., 2., 2.])
        thresholds = np.linspace(-1., 1., 1025)
        eligible = np.ones(len(values), dtype=bool)
        low, upper, background = ix.ACTIONS[0]
        with TemporaryDirectory(prefix='pr-index-witness-', dir=ix.R / 'tmp') as folder:
            root = Path(folder)
            (root / 'published').mkdir()
            for corrupt in (False, True):
                part = ix.fold.Product('toy', np.arange(len(values)), 2, values,
                                       ix.fold.canonical(values), None, [], [], {})
                static = np.asarray([part.register(part.reps[i]) for i in ix.STATIC_COLUMNS], dtype=np.uint32)
                ids = np.full(len(thresholds), part.register(part.reps[upper]), dtype=np.uint32)
                if corrupt:
                    ids[-1] = part.register(part.reps[low])
                probes = [(ids, signal, thresholds, eligible, (low, upper, background))]
                if corrupt:
                    with self.assertRaisesRegex(ValueError, 'direct FP64 replay'):
                        ix.write_book(root, root / 'published' / 'book.npy', part, static, probes, False)
                else:
                    ix.write_book(root, root / 'published' / 'book.npy', part, static, probes, False)

    def test_native_p47_overlap_exhausts_states_and_requires_both_complete_sets(self):
        dataset, risk = u.V, ix.RISK[0]
        jobs, old_jobs = ix.scan.tasks(), replay.old_index.scan.tasks()
        count, rank, minimum = replay.native_fields(dataset)
        cp = np.asarray([u.CP31[0], u.CP31[-1]])
        native = np.r_[np.arange(u.STATE_COUNT - 1, dtype=np.float64), np.inf]
        axes = {key: native for key in ix.RISK}
        old_axes = axes.copy()
        for phase in ('cal', 'test'):
            suffix = f'{phase}-{dataset}'
            axes[f'CP31-{suffix}'] = old_axes[f'CP31-{suffix}'] = cp.copy()
            masks = cp[:, None] >= np.asarray(u.CP31)[None, :]
            padding = np.zeros((len(cp), replay.old_index.u.WIDTH - u.WIDTH), dtype=bool)
            axes[f'masks-{suffix}'] = masks
            old_axes[f'masks-{suffix}'] = np.column_stack((masks, padding))
            for key in ix.RISK:
                axes[f'{key}-{suffix}'] = old_axes[f'{key}-{suffix}'] = native[[0, 1]]
        offsets = np.asarray([0, *([1] * len(jobs))], dtype=np.int64)
        grid = Path('.'), {'counts': {ix.TARGET: 1}}, axes
        older = grid[:2] + (old_axes,)

        def tile(line, width):
            last = u.STATE_COUNT - 1
            change = (7 * width + line) * u.STATE_COUNT + last
            return dict(**coordinates([7], [line], [last]),
                        change=np.asarray([0, change, change + 1]),
                        decisions=np.asarray([1, 2, 1], dtype=np.uint64),
                        conditions=np.asarray([4, 8, 4], dtype=np.uint16),
                        drop_fp=np.asarray([True]), drop_both=np.asarray([True]),
                        **{count: np.zeros((1, 7)), rank: np.zeros((1, 6)), minimum: np.zeros((1, 3))})

        def reader(row):
            default = dict(change=np.array([0]), decisions=np.array([1]), conditions=np.array([4]))

            def read(grid, job, fields):
                if job[0] == risk:
                    return {key: row[key] for key in fields}
                return {key: default[key] if key in default else row[key][:0] for key in fields}

            return read

        old_line, line = replay.history_lines()[-1]
        current, archived = tile(line, len(u.TRIPLES)), tile(old_line, len(replay.old_index.u.TRIPLES))
        layout = dict(offsets=offsets, slots=np.asarray([0], dtype=np.uint32))
        with (patch.object(ix, 'scan', SimpleNamespace(tasks=lambda: jobs, read=reader(current))),
              patch.object(replay.old_index, 'scan', SimpleNamespace(tasks=lambda: old_jobs, read=reader(archived)))):
            def compare():
                return replay.history_mapping(dataset, grid, offsets, older, layout)
            left, right, cases, samples = compare()
            np.testing.assert_array_equal(left, [0])
            np.testing.assert_array_equal(right, [0])
            self.assertEqual(len(cases) * u.STATE_COUNT, 3411200)
            self.assertEqual(samples, 4 * len(jobs))
            for key, position, error in (('conditions', -2, 'decisions and conditions'),
                                         ('state', -1, 'complete coordinates'),
                                         ('drop_both', -1, 'deletion flags'), (minimum, -1, 'ranks and margins')):
                baseline = archived[key].copy()
                archived[key][position] = ~baseline[position] if key == 'drop_both' else baseline[position] + 1
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, error):
                    compare()
                archived[key][:] = baseline
            altered = native.copy()
            altered[0] = -0.
            old_axes[risk] = altered
            with self.assertRaisesRegex(ValueError, 'shared native axis'):
                compare()

    def test_joint_fields_and_compact_bootstrap_are_private(self):
        self.assertIs(ix.scan, sys.modules['_pr_scan'])
        self.assertEqual(Path(sys.modules['pr_run'].__file__).parent.name, 'paired_replay')
        self.assertIs(replay.boot, sys.modules['_pr_te_bootstrap'])
        self.assertIs(replay.joint.boot, replay.boot)
        self.assertIsNot(replay.boot, replay.previous.boot)
        self.assertIsNot(replay.boot.alerts, replay.previous.boot.alerts)
        self.assertIsNot(replay.joint, replay.previous.joint)
        self.assertTrue(replay.boot._compact_draws_installed)
        self.assertFalse(hasattr(replay.previous.boot, '_compact_draws_installed'))
        values = dict(counts=np.zeros((2, 8), dtype=np.int16), against=np.zeros((2, 24), dtype=np.int16),
                      mask=np.zeros((2, 250), dtype=np.uint8))
        for key in replay.FIELDS:
            wrong = values[key].copy()
            wrong[-1, -1] = 1
            with self.assertRaisesRegex(ValueError, 'paired overlap ' + key):
                replay.same_joint(values, {**values, key: wrong}, 'fixture')


def historical_sample(dataset, older, grid):
    """Read a bounded sample from the two signed P47 line mappings."""
    archive = replay.old_index
    record, _ = archive.read_index(dataset, ())
    files = ('index', 'offsets', 'slots', 'static', *(f'code{i:02d}' for i in range(len(record['categories']))))
    record, old = archive.read_index(dataset, files)
    products = replay.score_alignment(record, archive.library(dataset, older, signals=False), dataset)
    ancestry = replay.JointEvidence(dataset, archive.u.TAG, archive.tag(dataset), record)
    fields = replay.native_fields(dataset)
    rows, locations = [], []
    for j, job in enumerate(archive.scan.tasks()):
        risk = job[0]
        ix.require(replay.exact_fp64(grid[2][risk], older[2][risk]), 'P56 smoke fixed native axes')
        replay.input_routes(dataset, risk, grid[2], older[2])
        book = archive.scan.read(older, job, (*replay.COORDINATES, *fields))
        for level in (0, 3, 5, 7):
            for old_line, line in replay.history_lines():
                lane = replay.lane_positions(book, level, old_line)
                if lane.start < lane.stop:
                    pos = lane.start + (lane.stop - lane.start) // 2
                    coord = risk, level, line, int(book['state'][pos])
                    rows.append((coord, tuple(book[key][pos] for key in fields)))
                    locations.append(int(old['offsets'][j]) + pos)
                    if len(rows) == 8:
                        return rows, np.asarray(locations, np.uint32), old, products, ancestry
    ix.require(rows, 'P56 P47 smoke has complete positions')
    return rows, np.asarray(locations, np.uint32), old, products, ancestry


def compact_sample(scratch, dataset, arrays, den):
    """Write compact fixtures and exercise the installed bootstrap reader."""
    stage = replay.boot
    signature = dict(test='P56 actual inputs')
    stamp = stage.digest(signature)
    blocks = {}
    for i, values in enumerate(arrays):
        loc = stage.relative(i, 0)
        base = scratch / loc
        metadata = replay.compact_draws.write_tile(base.with_suffix('.zst'), values)
        receipt = base.with_suffix('.json')
        key = dict(source=stamp, category=i, first=0, stop=len(values))
        stage.s.rs.fixed(receipt, dict(key=key, **metadata), False)
        blocks[loc] = stage.hashfile(receipt)
    np.save(scratch / 'roc_denominator.npy', den, allow_pickle=False)
    meta = dict(sizes=[len(a) for a in arrays], spec=signature, blocks=blocks)
    with patch.object(stage, 'check', lambda _: (scratch, meta)):
        tables, actual_den = stage.read(dataset)
    np.testing.assert_array_equal(den, actual_den)
    for table, raw in zip(tables, arrays, strict=True):
        np.testing.assert_array_equal(table[0].view(np.uint8), raw.view(np.uint8))
    return tables, actual_den


def real(dataset):
    """Recompute finite historical samples from P56 inputs without a P56 scan."""
    ix.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU only')
    ix.install()
    older = replay.old_index.scan.open_grid()
    data = u.prepare(older)
    axes = {risk: older[2][risk] for risk in ix.RISK}
    for phase in ('cal', 'test'):
        suffix = f'{phase}-{dataset}'
        axes[f'CP31-{suffix}'] = data.concentration[phase, dataset]['CP31']
        axes[f'masks-{suffix}'] = data.masks[phase, dataset]
        for j, risk in enumerate(ix.RISK):
            axes[f'{risk}-{suffix}'] = data.risk[phase, dataset][j]
    grid = older[:2] + (axes,)
    rows, b, old, earlier, signed = historical_sample(dataset, older, grid)
    coords = sorted((coord for coord, _ in rows), key=lambda row: (ix.RISK_ID[row[0]], *row[1:]))
    location = {coord: j for j, coord in enumerate(coords)}
    score_receipt = older[0], older[1], u.load(older[0] / 'inputs.json')
    library = ix.bind(ix.library, dict(ix.library.__globals__, scan_receipt=lambda _: score_receipt))
    _, _, _, products, risks, masks = library(dataset, grid)
    product_coords = coordinates(*zip(*(row[1:] for row in coords), strict=True))
    order = np.asarray([ix.RISK_ID[row[0]] for row in coords])
    groups = [(j, axes[ix.RISK[j]], slice(a, b)) for j, a, b in ix.fold.runs(order)]
    index = np.empty((len(products), len(ix.REF) + len(coords)), dtype=np.uint32)
    codes, statics = [], []
    for part, out in zip(products, index, strict=True):
        static, _ = ix.index_product(part, risks, masks, groups, product_coords, out)
        statics.append(static)
        codes.append(part.codes())
    static = np.stack(statics)
    current = dict(index=index, static=static, **{f'code{i:02d}': code for i, code in enumerate(codes)})
    with TemporaryDirectory(prefix='pr-index-smoke-', dir=ix.R / 'tmp') as folder:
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
            tables = tuple(np.empty((len(code), len(points.point.DETAIL))) for code in codes)
            points.point.fill(dataset, products, codes, tables, 2, False)
            _, controls = points.point.refs(tables, index, den, dataset != u.K)
            weights = [replay.boot.alerts.weights(part, state)
                       for part, state in zip(products, ix.draw.state_order(products), strict=True)]
            arrays = [(replay.boot.precision.compute(part, code, w[1]) if dataset == u.K
                       else replay.boot.alerts.compute(part, code, w))
                      for part, code, w in zip(products, codes, weights, strict=True)]
            paired, denominators = compact_sample(scratch, dataset, arrays, np.stack([w[3] for w in weights]))
            original = replay.joint.gather(paired, index[:, :len(ix.REF)], denominators)
            frozen = ix.draw.reference(dataset, ix.REF)
            for actual, j in zip(original, ([4] if dataset == u.K else [0, 1, 3]), strict=True):
                np.testing.assert_array_equal(actual, frozen[j].T)
            extra = replay.joint.gather(paired, static, denominators)
            ix.require(all(x.shape == (len(ix.STATIC), ix.draw.DRAWS) for x in extra), 'P56 six static draws')
            actual = replay.joint.evaluate(index[:, len(ix.REF):], replay.joint.expand_ptr(paired),
                                           denominators, replay.joint.reference(original))
    a = np.asarray([location[coord] for coord, _ in rows], dtype=np.uint32)
    values = list(map(np.stack, zip(*(fields for _, fields in rows), strict=True)))
    delta = points.point.verify_cell(tables, index[:, len(ix.REF) + a], den, controls, *values[:2],
                                     values[2] if len(values) == 3 else None, dataset)
    replay.compare_books(current, old, products, earlier, a, b, 'P56 P47 smoke')
    replay.compare_endpoints(products, earlier, dataset)
    replay.compare_static(current, old, products, earlier, dataset)
    replay.same_joint({key: value[a] for key, value in actual.items()},
                      signed.read(old['slots'][b]), 'P56 P47 smoke')
    print('P56 P47 smoke', dataset, 'positions', len(a), 'max native delta', max(delta),
          'paired draws', ix.draw.REPS, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--prior', choices=ix.DS)
    args = parser.parse_args()
    if args.prior:
        real(args.prior)
    else:
        unittest.main(argv=[__file__], verbosity=2)
