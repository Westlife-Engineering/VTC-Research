"""P50 synthetic indexing and bounded CPU witnesses from the signed P39 archive."""
from argparse import ArgumentParser
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import tw_grid as u
import tw_index as ix
import tw_points as points
import tw_replay as replay


def coordinates(mask, line, state):
    return dict(u=np.asarray(mask, np.uint16), line=np.asarray(line, np.uint8),
                state=np.asarray(state, np.uint16))


class TailWidthIndexTest(unittest.TestCase):
    def test_sparse_full_width_index_preserves_all_fp64_scores(self):
        rng = np.random.default_rng(50)
        values = rng.choice(np.array([0., -0., .5, np.nextafter(.5, 1.), 1.]), (24, len(ix.COLUMNS)))
        seq = np.arange(len(values))[::-1]
        risks = rng.choice([-1., 0., 1.], (len(ix.RISK), len(seq)))
        masks = rng.integers(0, 2, (len(seq), u.WIDTH), dtype=bool)
        axis = np.array([-1., 0., 1., np.inf])
        masks[:, -1] = masks[:, 0]
        data = coordinates([0, 0, 7, 8, 8], [0, 7, 3, 0, 7], [1, 3, 0, 1, 3])
        part = ix.fold.Product('fixture', seq, 7, values, ix.fold.canonical(values), None, [], [], {})
        out = np.full(len(ix.REF) + len(data['u']), np.iinfo(np.uint32).max, dtype=np.uint32)
        static, probes = ix.index_product(part, risks, masks, [(0, axis, slice(0, len(data['u'])))], data, out)
        with TemporaryDirectory(prefix='tw-index-unit-', dir=ix.R / 'tmp') as folder:
            path = Path(folder)
            (path / 'source').mkdir()
            target = path / 'book.npy'
            proof = ix.write_book(path / 'source', target, part, static, probes, False)
            book = ix.draw.reopen(path, {'book': proof})['book']
            check = ix.fold.Product('fixture', seq, 7, values, ix.fold.canonical(values), None, [], [], {})
            out_check = np.empty_like(out)
            static_check, probes_check = ix.index_product(
                check, risks, masks, [(0, axis, slice(0, len(data['u'])))], data, out_check)
            self.assertEqual(ix.write_book(path / 'source', target, check, static_check, probes_check, True), proof)
            np.testing.assert_array_equal(static_check, static)
            np.testing.assert_array_equal(out_check, out)
            np.testing.assert_array_equal(check.recover(book[static]).view(np.uint64),
                                          values[:, ix.STATIC_COLUMNS].view(np.uint64))
            for code, (mask, line, state) in zip(out[len(ix.REF):], zip(*data.values(), strict=True), strict=True):
                lo, up, background = u.ACTIONS[line]
                arm = np.where(risks[0, seq] < axis[state], lo, np.where(masks[seq, mask], up, background))
                expected = values[np.arange(len(seq)), arm]
                np.testing.assert_array_equal(check.recover(book[[code]]).ravel().view(np.uint64),
                                              expected.view(np.uint64))
        occupied = out[len(ix.REF):]
        owners, slots = ix.surface.reduce_columns(occupied[None, :])
        np.testing.assert_array_equal(occupied[owners[slots]], occupied)
        self.assertLess(len(owners), len(occupied), 'duplicate mask paths should retain distinct coordinates')

    def test_empty_axes_bounds_and_order_are_retained(self):
        jobs = [(risk, 0, u.WIDTH) for risk in ix.RISK[:3]]
        rows = {jobs[0][0]: coordinates([8], [7], [1]), jobs[1][0]: coordinates([], [], []),
                jobs[2][0]: coordinates([0, 2], [5, 0], [0, 2])}
        grid = Path('.'), {'counts': {ix.TARGET: 3}}, {job[0]: np.array([-1., 0., np.inf]) for job in jobs}
        scan = SimpleNamespace(read=lambda _, job, fields: {key: rows[job[0]][key] for key in fields})
        collect = ix.bind(ix.positions, dict(ix.positions.__globals__, scan=scan))
        offsets, positions = collect(grid, jobs, 3)
        np.testing.assert_array_equal(offsets, [0, 1, 1, 3])
        np.testing.assert_array_equal(positions['u'], [8, 0, 2])
        rows[jobs[0][0]]['u'][0] = 9
        with self.assertRaisesRegex(ValueError, 'point bounds'):
            collect(grid, jobs, 3)
        rows[jobs[0][0]]['u'][0] = 8
        rows[jobs[2][0]]['u'][:] = (2, 0)
        with self.assertRaisesRegex(ValueError, 'point order'):
            collect(grid, jobs, 3)

    def test_p39_aliases_share_one_signed_tile_but_keep_both_current_positions(self):
        from collections import Counter
        jobs = ix.scan.tasks()
        weighted = u.weighted
        older_jobs = weighted.tasks()
        source = next(key for key, count in Counter(u.PRIOR.values()).items() if count == 2)
        aliases = [name for name, reference in u.PRIOR.items() if reference == source]
        old_line, new_line = u.HISTORY_LINES[0]
        old_level = u.mixture.LEVELS.index(u.LEVELS[0])
        now = coordinates([0, 0], [new_line, new_line], [2, 4])
        now.update(drop_fp=np.ones(2, np.uint8), drop_both=np.zeros(2, np.uint8),
                   VisA_counts=np.zeros((2, 7), np.int64), VisA_rank=np.zeros((2, 6)),
                   VisA_minimum=np.zeros((2, 3)))
        past = dict(now, u=np.asarray([old_level, old_level], dtype=np.uint16),
                    line=np.asarray([old_line, old_line], dtype=np.uint8), state=now['state'].copy(),
                    drop_both=now['drop_both'].copy(), VisA_minimum=now['VisA_minimum'].copy())
        axis = np.array([-1., 0., 1., 2., 3., np.inf])
        axes = {key: axis for key in u.PRIOR}
        old_axes = {key: axis for key in u.PRIOR.values()}
        old_axes['CP31'] = np.asarray(u.mixture.LEVELS, dtype=np.float64)
        grid = Path('.'), {'counts': {ix.TARGET: 4}}, axes
        older = Path('.'), {}, old_axes
        offsets = np.r_[0, np.cumsum([2 * (job[0] in aliases) for job in jobs], dtype=np.int64)]
        older_offsets = np.r_[0, np.cumsum([2 * (job[0] == source) for job in older_jobs], dtype=np.int64)]
        older_index = dict(offsets=older_offsets, slots=np.arange(2, dtype=np.uint32))
        reads = Counter()

        def new_read(_, job, fields):
            return {key: now[key] if job[0] in aliases else now[key][:0] for key in fields}

        def old_read(_, job, fields):
            reads.update([job[0]])
            return {key: past[key] if job[0] == source else past[key][:0] for key in fields}

        with patch.object(ix.scan, 'read', new_read), patch.object(weighted, 'read', old_read):
            a, b, cases = replay.history_mapping('VisA', grid, offsets, older, older_index)
            np.testing.assert_array_equal(a, [0, 1, 2, 3])
            np.testing.assert_array_equal(b, [0, 1, 0, 1])
            self.assertEqual(reads, {name: 1 for name in set(u.PRIOR.values())})
            self.assertEqual(len(cases), 1980)
            self.assertEqual([row['risk'] for row in cases if row['points']], aliases)
            past['state'][1] = 3
            with self.assertRaisesRegex(ValueError, 'complete coordinates'):
                replay.history_mapping('VisA', grid, offsets, older, older_index)
            past['state'][1] = 4
            past['drop_both'][1] = 1
            with self.assertRaisesRegex(ValueError, 'single-deletion flags'):
                replay.history_mapping('VisA', grid, offsets, older, older_index)
            past['drop_both'][1] = 0
            past['VisA_minimum'][1, 1] = 1
            with self.assertRaisesRegex(ValueError, 'native readings'):
                replay.history_mapping('VisA', grid, offsets, older, older_index)

    def test_every_joint_field_matters_and_worker_state_is_private(self):
        import du_replay
        self.assertIsNot(replay.boot, du_replay.boot)
        self.assertIsNot(replay.boot.alerts, du_replay.boot.alerts)
        self.assertIsNot(replay.joint, du_replay.joint)
        self.assertIs(replay.joint.boot, replay.boot)
        fields = dict(counts=np.zeros((2, 8), dtype=np.int16), against=np.zeros((2, 24), dtype=np.int16),
                      mask=np.zeros((2, 250), dtype=np.uint8))
        for key in replay.FIELDS:
            wrong = fields[key].copy()
            wrong[-1, -1] = 1
            with self.assertRaisesRegex(ValueError, 'paired overlap ' + key):
                replay.same_joint(fields, {**fields, key: wrong}, 'fixture')


def one_signed_risk(original, source):
    """Authenticate P39's input files and load only the selected risk rows."""
    old = replay.old_index
    base, accepted, inputs = old.scan_receipt()
    j = u.mixture.RISK.index(source)
    axes = {'CP31': np.asarray(u.mixture.LEVELS, dtype=np.float64)}
    for phase, dataset in u.SPLITS:
        suffix = f'{phase}-{dataset}'
        path = base / (old.scan.rel((phase, dataset)) + '.npy')
        matrix = np.load(path, mmap_mode='r', allow_pickle=False)
        axes[f'{source}-{suffix}'] = matrix[j].copy()
        axes[f'CP31-{suffix}'] = original[2][f'CP31-{suffix}']
    axes[source] = np.unique(np.r_[np.concatenate([axes[f'{source}-{ph}-{d}'] for ph, d in u.SPLITS]), np.inf])
    ix.require(inputs['datasets'] == ix.previous.load(original[0] / 'inputs.json')['datasets'],
               'P50 signed P39 sample alignment')
    return base, accepted, axes


def history_samples(older, source):
    job = source, 0, u.mixture.WIDTH
    j = u.weighted.tasks(older[2]).index(job)
    fields = (*replay.COORDINATES, *(field for dataset in ix.DS for field in replay.native_fields(dataset)))
    row = u.weighted.read(older, job, fields)
    rows = []
    for level, (old_level, cut) in enumerate(replay.historical_levels(older)):
        if cut not in (.435, .435696935861624, .44):
            continue
        selected = []
        for old_line, line in u.HISTORY_LINES:
            span = replay.lane_positions(row, old_level, old_line)
            if span.stop > span.start:
                p = (span.start + span.stop - 1) // 2
                selected.append((level, line, int(row['state'][p]), old_line, p,
                                 {name: row[name][p] for name in fields if name not in replay.COORDINATES}))
        rows.extend(selected[:2])
    ix.require(rows, 'P50 complete historical witnesses')
    return j, rows


def source_rows(dataset, original, older, source, rows):
    """Use the signed P39 risk and CP31 rows with original per-arm FP64 scores."""
    return (ix.surface.library(dataset, original),
            np.concatenate([older[2][f'{source}-{phase}-{dataset}'] for phase in ('cal', 'test')]),
            np.concatenate([older[2][f'CP31-{phase}-{dataset}'] for phase in ('cal', 'test')]))


def compare_archive(dataset, grid, current_risk, source, original, older, job, rows, signed_input):
    with patch.dict(ix.library.__globals__, RISK=(current_risk,), scan_receipt=lambda grid=None: signed_input):
        cal, test, _, products, risks, masks = ix.library(dataset, grid)
    data = coordinates(*zip(*(row[:3] for row in rows), strict=True))
    group = [(0, grid[2][current_risk], slice(0, len(rows)))]
    index = np.empty((len(products), len(ix.REF) + len(rows)), dtype=np.uint32)
    full_codes, static = [], []
    old_record, old = replay.old_index.read_index(dataset, ('offsets', 'slots'))
    old_library, old_risk, old_cp = source_rows(dataset, original, older, source, rows)
    old_products = replay.score_alignment(old_record, old_library, dataset)
    ix.require(cal.samples == old_library[0].samples and test.samples == old_library[1].samples
               and np.array_equal(test.labels, old_library[1].labels), 'P50 signed P39 product rows')
    for part, earlier, out in zip(products, old_products, index, strict=True):
        static_id, _ = ix.index_product(part, risks, masks, group, data, out)
        book = part.codes()
        full_codes.append(book)
        static.append(static_id)
        np.testing.assert_array_equal(part.recover(book[static_id]).view(np.uint64),
                                      part.values[:, ix.STATIC_COLUMNS].view(np.uint64))
        np.testing.assert_array_equal(part.recover(book[out[:len(ix.REF)]]).view(np.uint64),
                                      earlier.values[:, :len(ix.REF)].view(np.uint64))
        ix.require(part.category == earlier.category and np.array_equal(part.seq, earlier.seq),
                   'P50 P39 exact product sequences')
        for code, (level, _, state, line, *_rest) in zip(out[len(ix.REF):], rows, strict=True):
            lo, up, bg = [ix.surface.COLUMNS.index(arm) for arm in u.h.TRIPLES[line]]
            threshold = older[2][source][state]
            choose = np.where(old_risk[earlier.seq] < threshold, lo,
                              np.where(old_cp[earlier.seq] >= u.LEVELS[level], up, bg))
            expected = earlier.values[np.arange(len(earlier.seq)), choose]
            actual = part.recover(book[[code]]).ravel()
            np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))
    tables = tuple(np.empty((len(code), len(points.point.DETAIL))) for code in full_codes)
    points.point.fill(dataset, products, full_codes, tables, 2, False)
    denominator = u.h.hf.DEN[dataset]
    _, controls = points.point.refs(tables, index, denominator, dataset != u.K)
    expected = {name: np.stack([row[-1][name] for row in rows]) for name in replay.native_fields(dataset)}
    observed = [expected[dataset + suffix] for suffix in ('_counts', '_rank')]
    least = expected[dataset + '_minimum'] if controls is not None else None
    ids = index[:, len(ix.REF):]
    delta = points.point.verify_cell(tables, ids, denominator, controls, *observed, least, dataset)
    states = ix.draw.state_order(products)
    alerts, precision = replay.boot.alerts, replay.boot.precision
    weights = [alerts.weights(part, state) for part, state in zip(products, states, strict=True)]
    tables = [[(precision.compute(part, code, w[1]) if dataset == u.K else alerts.compute(part, code, w))]
              for part, code, w in zip(products, full_codes, weights, strict=True)]
    den = np.stack([w[3] for w in weights])
    control = replay.joint.gather(tables, index[:, :len(ix.REF)], den)
    frozen = ix.draw.reference(dataset, ix.REF)
    for actual, k in zip(control, ([4] if dataset == u.K else [0, 1, 3]), strict=True):
        np.testing.assert_array_equal(actual, frozen[k].T)
    fixed = replay.joint.gather(tables, np.stack(static), den)
    ix.require(all(x.shape == (6, ix.draw.DRAWS) for x in fixed), 'P50 static draw coverage')
    actual = replay.joint.evaluate(ids, replay.joint.expand_ptr(tables), den, replay.joint.reference(control))
    expected = dict(zip(replay.FIELDS, ix.draw.compare_all(replay.joint.gather(tables, ids, den), control, ix.REF),
                        strict=True))
    replay.same_joint(actual, expected, 'P50 direct Python witness')
    historical = replay.JointEvidence(dataset, 'mixture', replay.old_index.tag(dataset), old_record)
    positions = np.asarray([int(old['offsets'][job]) + row[4] for row in rows], np.uint32)
    replay.same_joint(actual, historical.read(old['slots'][positions]), 'P50 signed P39 witness')
    print('P50 historical smoke', dataset, source, 'positions', len(rows), 'max native delta', max(delta),
          'paired draws', ix.draw.REPS, flush=True)


def real():
    ix.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU only')
    ix.install()
    u.verify_archive()
    current_risk = 'TW0008'
    source = u.PRIOR[current_risk]
    original = u.surface.open_grid()
    older = one_signed_risk(original, source)
    data = u.prepare((original, older), (current_risk,))
    j, rows = history_samples(older, source)
    axes = {current_risk: older[2][source]}
    for phase, dataset in u.SPLITS:
        axes[f'masks-{phase}-{dataset}'] = data.masks[phase, dataset]
        axes[f'{current_risk}-{phase}-{dataset}'] = data.risk[phase, dataset][0]
    grid = original[0], original[1], axes
    signed_input = original[0], original[1], ix.previous.load(original[0] / 'inputs.json')
    with TemporaryDirectory(prefix='tw-index-replay-', dir=ix.R / 'tmp') as folder:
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
                compare_archive(dataset, grid, current_risk, source, original, older, j, rows, signed_input)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--prior', action='store_true')
    args = parser.parse_args()
    if args.prior:
        real()
    else:
        unittest.main(argv=[__file__], verbosity=2)
