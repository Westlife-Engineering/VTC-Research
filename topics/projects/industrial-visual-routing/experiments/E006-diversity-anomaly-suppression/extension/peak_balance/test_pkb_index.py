"""P57 synthetic index checks and bounded read-only P50/P47 witnesses."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import os
import sys
import unittest
from unittest.mock import patch

import numpy as np

import pkb_grid as u
import pkb_index as ix
import pkb_points as points
import pkb_replay as replay


def coordinates(level, line, state):
    return dict(u=np.asarray(level, np.uint16), line=np.asarray(line, np.uint8),
                state=np.asarray(state, np.uint16))


class PeakBalanceIndexTest(unittest.TestCase):
    def test_full_width_index_reopens_and_recovers_all_exact_scores(self):
        keys = ix.RISK
        jobs = [(key, 0, u.WIDTH) for key in keys]
        axis = np.array([-1., 0., 1., np.inf])
        axes = {key: axis for key in keys}
        rows = {key: coordinates([], [], []) for key in keys}
        rows[keys[0]] = coordinates([0, 0, 1, 2], [0, 0, 4, 7], [0, 2, 1, 2])
        rows[keys[-1]] = coordinates([1, 2], [1, 7], [1, 3])
        rng = np.random.default_rng(47)
        values = rng.choice(np.array([0., -0., .5, np.nextafter(.5, 1.), 1.]), (20, len(ix.COLUMNS)))
        seq = np.arange(len(values))[::-1]
        risks = rng.choice(axis[:-1], (len(keys), len(seq)))
        masks = rng.integers(0, 2, (len(seq), u.WIDTH), dtype=bool)
        masks[:, 1] = masks[:, 0]
        masks[:, 2] = ~masks[:, 0]
        dataset = ix.DS[0]
        cal = SimpleNamespace(sha256='cal')
        test = SimpleNamespace(sha256='test', products=['toy'])

        def product():
            return ix.fold.Product('toy', seq, 5, values, ix.fold.canonical(values), None, [], [], {})

        with TemporaryDirectory(prefix='pkb-index-unit-', dir=ix.R / 'tmp') as folder:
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
            rows[keys[-1]]['u'][-1] = 3
            with self.assertRaisesRegex(ValueError, 'point bounds'):
                positions(grid, jobs, 6)
            rows[keys[-1]]['u'][-1] = 1
            rows[keys[-1]]['line'][-1] = 1
            rows[keys[-1]]['state'][-1] = 1
            with self.assertRaisesRegex(ValueError, 'point order'):
                positions(grid, jobs, 6)
            rows[keys[-1]] = coordinates([1, 2], [1, 7], [1, 3])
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
        with TemporaryDirectory(prefix='pkb-index-witness-', dir=ix.R / 'tmp') as folder:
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

    def test_historical_axes_cover_all_shared_states_and_complete_coordinates(self):
        dataset = u.V
        jobs = ix.scan.tasks()
        fields = replay.native_fields(dataset)
        count, rank, minimum = fields
        cp = np.asarray([u.CP31[0], u.CP31[-1]])
        native = np.r_[np.arange(u.STATE_COUNT - 1, dtype=np.float64), np.inf]
        axes = {key: native for key in ix.RISK}

        def make_axes(old_width, old_risks):
            old = {key: native for key in old_risks}
            for phase in ('cal', 'test'):
                suffix = f'{phase}-{dataset}'
                axes[f'CP31-{suffix}'] = old[f'CP31-{suffix}'] = cp.copy()
                masks = cp[:, None] >= np.asarray(u.CP31)[None, :]
                old_masks = np.zeros((len(cp), old_width), dtype=bool)
                old_masks[:, replay.OLD_LEVELS] = masks
                axes[f'masks-{suffix}'], old[f'masks-{suffix}'] = masks, old_masks
                for key in u.PRIORS:
                    axes[f'{key}-{suffix}'] = native[[0, 1]]
                for key in old_risks:
                    old[f'{key}-{suffix}'] = native[[0, 1]]
            return old

        def tile(level, width):
            last = u.STATE_COUNT - 1
            change = level * width * u.STATE_COUNT + last
            return dict(**coordinates([level], [0], [last]),
                        change=np.asarray([0, change, change + 1]),
                        decisions=np.asarray([1, 2, 1], dtype=np.uint64),
                        conditions=np.asarray([4, 8, 4], dtype=np.uint16),
                        drop_fp=np.asarray([True]), drop_both=np.asarray([True]),
                        **{count: np.zeros((1, 7)), rank: np.zeros((1, 6)), minimum: np.zeros((1, 3))})

        offsets = np.r_[0, np.cumsum([job[0] in u.PRIORS for job in jobs], dtype=np.int64)]
        grid = Path('.'), {'counts': {ix.TARGET: int(offsets[-1])}}, axes
        row = tile(u.WIDTH - 1, len(u.TRIPLES))
        reader = SimpleNamespace(tasks=lambda: jobs, read=lambda _, _job, requested: {
            key: row[key] for key in requested})
        with patch.object(ix, 'scan', reader):
            for source, index in replay.HISTORIES.items():
                predecessor = index.u
                old_jobs = index.scan.tasks()
                prior_risks = {old for name, old in u.PRIORS.values() if name == source}
                old_axes = make_axes(predecessor.WIDTH, prior_risks)
                older = grid[:2] + (old_axes,)
                old_offsets = np.r_[0, np.cumsum([job[0] in prior_risks for job in old_jobs], dtype=np.int64)]
                archived = tile(replay.OLD_LEVELS[-1], len(predecessor.TRIPLES))
                historical = SimpleNamespace(u=predecessor, scan=SimpleNamespace(
                    tasks=lambda: old_jobs, read=lambda _, _job, requested: {key: archived[key] for key in requested}))
                layout = dict(offsets=old_offsets, slots=np.arange(old_offsets[-1], dtype=np.uint32))

                def compare():
                    return replay.history_mapping(dataset, source, historical, grid, offsets, older, layout)

                left, right, cases, samples = compare()
                number = replay.PRIOR_COUNT[source]
                self.assertEqual(len(left), number)
                self.assertEqual(len(right), number)
                self.assertEqual(len(cases) * u.STATE_COUNT, number * 3 * 16400)
                self.assertEqual(samples, 4 * number)
                for key, position, error in (('conditions', -2, 'decisions and conditions'),
                                             ('state', -1, 'complete coordinates'),
                                             ('drop_both', -1, 'deletion flags'), (minimum, -1, 'ranks and margins')):
                    baseline = archived[key].copy()
                    archived[key][position] = ~baseline[position] if key == 'drop_both' else baseline[position] + 1
                    with self.subTest(source=source, key=key), self.assertRaisesRegex(ValueError, error):
                        compare()
                    archived[key][:] = baseline

    def test_joint_slot_pairs_are_checked_in_bounded_batches(self):
        self.assertIs(replay.boot, sys.modules['_pkb_te_bootstrap'])
        self.assertIs(replay.joint.boot, replay.boot)
        self.assertIsNot(replay.boot, replay.previous.boot)
        self.assertIsNot(replay.boot.alerts, replay.previous.boot.alerts)
        self.assertIsNot(replay.joint, replay.previous.joint)
        self.assertTrue(replay.boot._compact_draws_installed)
        self.assertFalse(hasattr(replay.previous.boot, '_compact_draws_installed'))
        left = np.asarray([4, 9, 4, 5, 4], dtype=np.uint32)
        right = np.asarray([40, 90, 40, 50, 41], dtype=np.uint32)
        events = []

        def read(ids):
            events.append(ids.tolist())
            return dict(counts=np.zeros((len(ids), 8), dtype=np.int16),
                        against=np.zeros((len(ids), 24), dtype=np.int16),
                        mask=np.zeros((len(ids), 250), dtype=np.uint8))

        with patch.object(replay, 'JOINT_BATCH', 2):
            signed = SimpleNamespace(read=read)
            self.assertEqual(replay.compare_joint(signed, signed, left, right, 'fixture'), 4)
            self.assertEqual(events, [[4, 4], [40, 41], [5, 9], [50, 90]])
            for key in replay.FIELDS:
                def altered(ids):
                    result = read(ids)
                    result[key][ids == 90, -1] = 1
                    return result

                with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'paired overlap ' + key):
                    replay.compare_joint(signed, SimpleNamespace(read=altered), left, right, 'fixture')


def historical_sample(dataset, source, archive, older, grid, selected):
    """Take a few actual complete positions from the shared three CP31 gates."""
    record, _ = archive.read_index(dataset, ())
    files = ('index', 'offsets', 'slots', 'static', *(f'code{i:02d}' for i in range(len(record['categories']))))
    record, old = archive.read_index(dataset, files)
    products = replay.score_alignment(record, archive.library(dataset, older, signals=False), dataset)
    ancestry = replay.JointEvidence(dataset, archive.u.TAG, archive.tag(dataset), record)
    fields = replay.native_fields(dataset)
    jobs = archive.scan.tasks()
    by_risk = {job[0]: j for j, job in enumerate(jobs)}
    rows, locations = [], []
    for risk in selected:
        name, old_risk = u.PRIORS[risk]
        if name != source:
            continue
        j = by_risk[old_risk]
        ix.require(replay.exact_fp64(grid[2][risk], older[2][old_risk]), 'P57 smoke fixed native axes')
        replay.input_routes(dataset, source, risk, old_risk, grid[2], older[2])
        book = archive.scan.read(older, jobs[j], (*replay.COORDINATES, *fields))
        for level, old_level, _ in replay.common_levels(archive.u):
            lane = replay.lane_positions(book, old_level, 0)
            if lane.start < lane.stop:
                pos = lane.start + (lane.stop - lane.start) // 2
                coord = risk, level, 0, int(book['state'][pos])
                rows.append((coord, tuple(book[key][pos] for key in fields)))
                locations.append(int(old['offsets'][j]) + pos)
    ix.require(rows, f'P57 {source} smoke has complete positions')
    return rows, np.asarray(locations, np.uint32), old, products, ancestry


def compact_sample(scratch, dataset, arrays, den):
    """Write compact fixtures and exercise the installed bootstrap reader."""
    stage = replay.boot
    signature = dict(test='P57 actual inputs')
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
    """Recompute finite historical samples from P57 inputs without a P57 scan."""
    ix.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU only')
    ix.install()
    histories = u.histories()
    eligible = [risk for risk in ix.RISK if risk in u.DESIGN and risk in u.PRIORS]
    selected = (eligible[0], eligible[-1], *u.REFERENCES)
    data = u.prepare(histories, selected)
    axes = {risk: u.rd.grid(data.risk, j)[0] for j, risk in enumerate(selected)}
    older = histories['P47']
    for phase in ('cal', 'test'):
        suffix = f'{phase}-{dataset}'
        axes[f'CP31-{suffix}'] = data.concentration[phase, dataset]['CP31']
        axes[f'masks-{suffix}'] = data.masks[phase, dataset]
        for j, risk in enumerate(selected):
            axes[f'{risk}-{suffix}'] = data.risk[phase, dataset][j]
    grid = older[:2] + (axes,)
    samples = {source: historical_sample(dataset, source, archive, histories[source], grid, selected)
               for source, archive in replay.HISTORIES.items()}
    native = {}
    for rows, *_ in samples.values():
        for coord, fields in rows:
            native.setdefault(coord, fields)
    coords = sorted(native, key=lambda row: (ix.RISK_ID[row[0]], *row[1:]))
    location = {coord: j for j, coord in enumerate(coords)}
    score_receipt = older[0], older[1], u.load(older[0] / 'inputs.json')
    library = ix.bind(ix.library, dict(ix.library.__globals__, scan_receipt=lambda _: score_receipt))
    _, _, _, products, _, _ = library(dataset, grid, signals=False)
    risks = np.column_stack([data.risk[phase, dataset] for phase in ('cal', 'test')])
    masks = np.concatenate([data.masks[phase, dataset] for phase in ('cal', 'test')])
    product_coords = coordinates(*zip(*(row[1:] for row in coords), strict=True))
    order = np.asarray([selected.index(row[0]) for row in coords])
    groups = [(j, axes[selected[j]], slice(a, b)) for j, a, b in ix.fold.runs(order)]
    index = np.empty((len(products), len(ix.REF) + len(coords)), dtype=np.uint32)
    codes, statics = [], []
    for part, out in zip(products, index, strict=True):
        static, _ = ix.index_product(part, risks, masks, groups, product_coords, out)
        statics.append(static)
        codes.append(part.codes())
    static = np.stack(statics)
    current = dict(index=index, static=static, **{f'code{i:02d}': code for i, code in enumerate(codes)})
    with TemporaryDirectory(prefix='pkb-index-smoke-', dir=ix.R / 'tmp') as folder:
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
            ix.require(all(x.shape == (len(ix.STATIC), ix.draw.DRAWS) for x in extra), 'P57 six static draws')
            actual = replay.joint.evaluate(index[:, len(ix.REF):], replay.joint.expand_ptr(paired),
                                           denominators, replay.joint.reference(original))
    for source, (rows, b, old, earlier, signed) in samples.items():
        a = np.asarray([location[coord] for coord, _ in rows], dtype=np.uint32)
        values = list(map(np.stack, zip(*(fields for _, fields in rows), strict=True)))
        delta = points.point.verify_cell(tables, index[:, len(ix.REF) + a], den, controls, *values[:2],
                                         values[2] if len(values) == 3 else None, dataset)
        replay.compare_books(current, old, products, earlier, a, b, f'P57 {source} smoke')
        replay.compare_endpoints(products, earlier, replay.HISTORIES[source], dataset, source)
        replay.compare_static(current, old, products, earlier, dataset)
        replay.same_joint({key: value[a] for key, value in actual.items()},
                          signed.read(old['slots'][b]), f'P57 {source} smoke')
        print('P57', source, 'smoke', dataset, 'positions', len(a), 'max native delta', max(delta),
              'paired draws', ix.draw.REPS, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--prior', choices=ix.DS)
    args = parser.parse_args()
    if args.prior:
        real(args.prior)
    else:
        unittest.main(argv=[__file__], verbosity=2)
