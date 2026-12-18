"""Synthetic P62 index checks and bounded recomputation of signed P57 witnesses."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import os
import sys
import unittest
from unittest.mock import patch

import numpy as np

import tp_grid as u
import tp_index as ix
import tp_points as points
import tp_replay as replay
import test_pkb_index as old_test

coordinates = old_test.coordinates
compact_sample = ix.bind(old_test.compact_sample, dict(vars(old_test), replay=replay))


class ThirdPeakIndexTest(unittest.TestCase):
    def test_index_round_trip_preserves_neighbor_floats_and_signed_zero(self):
        axis = np.array([-1., 0., 1., np.inf])
        keys = ix.RISK
        jobs = ix.scan.tasks()
        axes = {key: axis for key in keys}
        rows = {key: coordinates([], [], []) for key in keys}
        rows[keys[0]] = coordinates([0, 0, 1, 2], [0, 0, 1, 2], [0, 2, 1, 2])
        rows[keys[-1]] = coordinates([1, 2], [1, 2], [1, 3])
        rng = np.random.default_rng(62)
        codes = np.array([0., -0., .5, np.nextafter(.5, 1.), 1.])
        values = rng.choice(codes, (20, len(ix.COLUMNS)))
        seq = np.arange(len(values))[::-1]
        risks = rng.choice(axis[:-1], (len(keys), len(seq)))
        masks = rng.integers(0, 2, (len(seq), u.WIDTH), dtype=bool)
        dataset = ix.DS[0]

        def part():
            return ix.fold.Product('toy', seq, 5, values, ix.fold.canonical(values), None, [], [], {})

        with TemporaryDirectory(prefix='tp-index-unit-', dir=ix.R / 'tmp') as folder:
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
            library = SimpleNamespace(sha256='toy', products=['toy'])
            scope = dict(ix.build.__globals__, scan=scan, R=scratch, allocate=allocate, run_dir=lambda _: path,
                         check=lambda grid=None: 'scratch', positions=positions,
                         library=lambda *_: (library, library, [], (part(),), risks, masks))
            build = ix.bind(ix.build, scope)
            reopen = ix.bind(ix.read_index, scope)
            with patch.object(u, 'STATE_COUNT', len(axis)):
                build(dataset, False)
                build(dataset, True)
                _, arrays = reopen(dataset, None)
            np.testing.assert_array_equal(arrays['offsets'], [0, *([4] * (len(keys) - 1)), 6])
            occupied = arrays['index'][0, len(ix.REF):]
            np.testing.assert_array_equal(occupied[arrays['owners'][arrays['slots']]], occupied)
            expected = []
            for key in keys:
                for level, line, state in zip(*rows[key].values(), strict=True):
                    low, upper, background = ix.ACTIONS[line]
                    arm = np.where(risks[ix.RISK_ID[key], seq] < axis[state], low,
                                   np.where(masks[seq, level], upper, background))
                    expected.append(values[np.arange(len(seq)), arm])
            recovered = part().recover(arrays['code00'][occupied])
            np.testing.assert_array_equal(recovered.view(np.uint64), np.asarray(expected).T.view(np.uint64))

    def test_historical_mapping_checks_each_action(self):
        dataset = u.V
        archive = replay.p57
        jobs, old_jobs = ix.scan.tasks(), archive.scan.tasks()
        axis = np.r_[np.arange(u.STATE_COUNT - 1, dtype=np.float64), np.inf]
        now_axes = {key: axis for key in ix.RISK}
        old_axes = {key: axis for _, key in u.PRIORS.values()}
        cp = np.asarray([u.CP31[0], u.CP31[-1]])
        for phase in ('cal', 'test'):
            suffix = f'{phase}-{dataset}'
            for axes in (now_axes, old_axes):
                for key in tuple(axes):
                    if key in ix.RISK or key in archive.RISK:
                        axes[f'{key}-{suffix}'] = axis[[0, 1]]
                axes[f'CP31-{suffix}'] = cp
                axes[f'masks-{suffix}'] = cp[:, None] >= np.asarray(u.CP31)[None, :]
        count, rank, minimum = replay.native_fields(dataset)

        def tile(width):
            level, line, state = 2, 2, 17
            offset = (level * width + line) * u.STATE_COUNT + state
            return dict(**coordinates([level], [line], [state]), change=np.array([0, offset, offset + 1]),
                        decisions=np.array([1, 2, 1], np.uint64), conditions=np.array([4, 8, 4], np.uint16),
                        drop_fp=np.array([True]), drop_both=np.array([True]),
                        **{count: np.zeros((1, 7)), rank: np.zeros((1, 6)), minimum: np.zeros((1, 3))})

        offsets = np.r_[0, np.cumsum([job[0] in u.PRIORS for job in jobs], dtype=np.int64)]
        old_risks = {old for _, old in u.PRIORS.values()}
        earlier = np.r_[0, np.cumsum([job[0] in old_risks for job in old_jobs], dtype=np.int64)]
        receipt = {'counts': {ix.TARGET: len(u.PRIORS)}}
        now, old = tile(len(u.LINES)), tile(len(archive.u.LINES))
        old_index = dict(offsets=earlier, slots=np.arange(earlier[-1], dtype=np.uint32))

        def reader(jobs, tile):
            return SimpleNamespace(tasks=lambda: jobs, read=lambda _, _job, keys: {key: tile[key] for key in keys})

        with patch.object(ix, 'scan', reader(jobs, now)):
            historical = SimpleNamespace(u=archive.u, scan=reader(old_jobs, old))

            def compare():
                return replay.history_mapping(dataset, 'P57', historical, (Path('.'), receipt, now_axes),
                                              offsets, (Path('.'), receipt, old_axes), old_index)

            first, second, cases, samples = compare()
            self.assertEqual(len(first), len(u.PRIORS))
            self.assertEqual(len(second), len(u.PRIORS))
            self.assertEqual(len(cases) * u.STATE_COUNT, 2_214_000)
            self.assertEqual(samples, 4 * len(u.PRIORS))
            for key, position, error in (('conditions', -2, 'decisions and conditions'),
                                         ('state', -1, 'complete coordinates'),
                                         ('drop_both', -1, 'deletion flags'), (minimum, -1, 'ranks and margins')):
                baseline = old[key].copy()
                old[key][position] = ~baseline[position] if key == 'drop_both' else baseline[position] + 1
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, error):
                    compare()
                old[key][:] = baseline

    def test_compact_stage_is_private(self):
        self.assertIs(replay.boot, sys.modules['_tp_te_bootstrap'])
        self.assertIs(replay.joint.boot, replay.boot)
        self.assertIsNot(replay.boot, replay.previous.boot)
        self.assertIsNot(replay.joint, replay.previous.joint)
        self.assertIsNot(replay.boot.alerts, replay.previous.boot.alerts)
        self.assertTrue(replay.boot._compact_draws_installed)
        self.assertEqual(replay.boot.tag('VisA'), 'third-peak-bootstrap-VisA')
        self.assertEqual(replay.joint.tag('VisA'), 'third-peak-joint-VisA')


def sample_positions(dataset, grid, selected):
    archive = replay.p57
    record, _ = archive.read_index(dataset, ())
    files = ('index', 'offsets', 'slots', 'static', *(f'code{i:02d}' for i in range(len(record['categories']))))
    record, old = archive.read_index(dataset, files)
    products = replay.score_alignment(record, archive.library(dataset, grid, signals=False), dataset)
    signed = replay.JointEvidence(dataset, archive.u.TAG, archive.tag(dataset), record)
    fields = replay.native_fields(dataset)
    jobs = archive.scan.tasks()
    by_risk = {job[0]: j for j, job in enumerate(jobs)}
    rows, locations = [], []
    for risk in selected:
        _, old_risk = u.PRIORS[risk]
        j = by_risk[old_risk]
        book = archive.scan.read(grid, jobs[j], (*replay.COORDINATES, *fields))
        for level, old_level, _ in replay.common_levels(archive.u):
            for line, old_line in u.HISTORY_LINES:
                lane = replay.lane_positions(book, old_level, old_line)
                if lane.start == lane.stop:
                    continue
                pos = (lane.start + lane.stop) // 2
                rows.append(((risk, level, line, int(book['state'][pos])), tuple(book[key][pos] for key in fields)))
                locations.append(int(old['offsets'][j]) + pos)
    ix.require(rows and {coord[2] for coord, _ in rows} == set(u.LINES), 'P62 real probes cover each action')
    return rows, np.asarray(locations, np.uint32), old, products, signed


def real(dataset):
    ix.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU only')
    ix.install()
    ap_dataset = dataset == u.p57.K
    histories = u.histories()
    older = histories['P57']
    selected = tuple(u.PRIORS)[::len(u.PRIORS) - 1]
    rows, locations, old, earlier, signed = sample_positions(dataset, older, selected)
    data = u.prepare(histories, selected)
    axes = {risk: u.rd.grid(data.risk, j)[0] for j, risk in enumerate(selected)}
    risks = np.column_stack([data.risk[phase, dataset] for phase in ('cal', 'test')])
    masks = np.concatenate([data.masks[phase, dataset] for phase in ('cal', 'test')])
    library = ix.bind(ix.library, dict(ix.library.__globals__,
                                     scan_receipt=lambda _: (*older[:2], u.load(older[0] / 'inputs.json'))))
    _, _, _, products, _, _ = library(dataset, older, signals=False)
    coords = coordinates(*zip(*(coord[1:] for coord, _ in rows), strict=True))
    order = np.asarray([selected.index(coord[0]) for coord, _ in rows])
    groups = [(j, axes[selected[j]], slice(a, b)) for j, a, b in ix.fold.runs(order)]
    index = np.empty((len(products), len(ix.REF) + len(rows)), dtype=np.uint32)
    codes, statics = [], []
    for part, out in zip(products, index, strict=True):
        static, _ = ix.index_product(part, risks, masks, groups, coords, out)
        statics.append(static)
        codes.append(part.codes())
    static = np.stack(statics)
    current = dict(index=index, static=static, **{f'code{i:02d}': code for i, code in enumerate(codes)})
    with TemporaryDirectory(prefix='tp-index-probe-', dir=ix.R / 'tmp') as folder:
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
            _, controls = points.point.refs(tables, index, den, not ap_dataset)
            weights = [replay.boot.alerts.weights(part, state)
                       for part, state in zip(products, ix.draw.state_order(products), strict=True)]
            arrays = [(replay.boot.precision.compute(part, code, w[1]) if ap_dataset
                       else replay.boot.alerts.compute(part, code, w))
                      for part, code, w in zip(products, codes, weights, strict=True)]
            paired, denominators = compact_sample(scratch, dataset, arrays, np.stack([w[3] for w in weights]))
            original = replay.joint.gather(paired, index[:, :len(ix.REF)], denominators)
            frozen = ix.draw.reference(dataset, ix.REF)
            for actual, j in zip(original, ([4] if ap_dataset else [0, 1, 3]), strict=True):
                np.testing.assert_array_equal(actual, frozen[j].T)
            extra = replay.joint.gather(paired, static, denominators)
            ix.require(all(x.shape == (len(ix.STATIC), ix.draw.DRAWS) for x in extra), 'P62 six static draws')
            actual = replay.joint.evaluate(index[:, len(ix.REF):], replay.joint.expand_ptr(paired),
                                           denominators, replay.joint.reference(original))
    native = list(map(np.stack, zip(*(fields for _, fields in rows), strict=True)))
    delta = points.point.verify_cell(tables, index[:, len(ix.REF):], den, controls, *native[:2],
                                     native[2] if len(native) == 3 else None, dataset)
    replay.compare_books(current, old, products, earlier, np.arange(len(rows)), locations, 'P62 real P57')
    replay.compare_endpoints(products, earlier, replay.p57, dataset, 'P57')
    replay.compare_static(current, old, products, earlier, dataset)
    replay.same_joint(actual, signed.read(old['slots'][locations]), 'P62 real P57')
    print('P62 real P57', dataset, 'positions', len(rows), 'max native delta', max(delta),
          'paired draws', ix.draw.REPS, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--prior', choices=ix.DS)
    args = parser.parse_args()
    if args.prior:
        real(args.prior)
    else:
        unittest.main(argv=[__file__], verbosity=2)
