"""P49 synthetic indexing and bounded CPU witnesses from the signed P45 archive."""
from argparse import ArgumentParser
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import lc_grid as u
import lc_index as ix
import lc_points as points
import lc_replay as replay


def coordinates(mask, line, state):
    return dict(u=np.asarray(mask, np.uint16), line=np.asarray(line, np.uint8),
                state=np.asarray(state, np.uint16))


class LowCrossingIndexTest(unittest.TestCase):
    def test_sparse_full_width_index_preserves_all_fp64_scores(self):
        rng = np.random.default_rng(49)
        values = rng.choice(np.array([0., -0., .5, np.nextafter(.5, 1.), 1.]), (24, len(ix.COLUMNS)))
        seq = np.arange(len(values))[::-1]
        risks = rng.choice([-1., 0., 1.], (len(ix.RISK), len(seq)))
        masks = rng.integers(0, 2, (len(seq), u.WIDTH), dtype=bool)
        axis = np.array([-1., 0., 1., np.inf])
        masks[:, -1] = masks[:, 0]
        data = coordinates([0, 0, 13, 14, 14], [0, 175, 161, 0, 175], [1, 3, 0, 1, 3])
        part = ix.fold.Product('fixture', seq, 7, values, ix.fold.canonical(values), None, [], [], {})
        out = np.full(len(ix.REF) + len(data['u']), np.iinfo(np.uint32).max, dtype=np.uint32)
        static, probes = ix.index_product(part, risks, masks, [(0, axis, slice(0, len(data['u'])))], data, out)
        with TemporaryDirectory(prefix='lc-index-unit-', dir=ix.R / 'tmp') as folder:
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
        rows = {jobs[0][0]: coordinates([14], [175], [1]), jobs[1][0]: coordinates([], [], []),
                jobs[2][0]: coordinates([0, 2], [5, 0], [0, 2])}
        grid = Path('.'), {'counts': {ix.TARGET: 3}}, {job[0]: np.array([-1., 0., np.inf]) for job in jobs}
        scan = SimpleNamespace(read=lambda _, job, fields: {key: rows[job[0]][key] for key in fields})
        collect = ix.bind(ix.positions, dict(ix.positions.__globals__, scan=scan))
        offsets, positions = collect(grid, jobs, 3)
        np.testing.assert_array_equal(offsets, [0, 1, 1, 3])
        np.testing.assert_array_equal(positions['u'], [14, 0, 2])
        rows[jobs[0][0]]['u'][0] = 15
        with self.assertRaisesRegex(ValueError, 'point bounds'):
            collect(grid, jobs, 3)
        rows[jobs[0][0]]['u'][0] = 14
        rows[jobs[2][0]]['u'][:] = (2, 0)
        with self.assertRaisesRegex(ValueError, 'point order'):
            collect(grid, jobs, 3)

    def test_p45_overlap_covers_every_lane_and_rejects_drift_in_coordinates_and_native_metrics(self):
        older = replay.old_grid
        jobs = ix.scan.tasks()
        older_jobs = [(risk, 0, u.WIDTH) for risk in older.RISK]
        risk = next(job[0] for job in jobs if job[0] in older.RISK)
        old_line, new_line = u.HISTORY_LINES[0]
        now = coordinates([0, 0], [new_line, new_line], [2, 4])
        now.update(drop_fp=np.ones(2, np.uint8), drop_both=np.zeros(2, np.uint8),
                   VisA_counts=np.zeros((2, 7), np.int64), VisA_rank=np.zeros((2, 6)),
                   VisA_minimum=np.zeros((2, 3)))
        old = dict(now, line=np.asarray([old_line, old_line], dtype=np.uint8), state=now['state'].copy(),
                   drop_both=now['drop_both'].copy(), VisA_minimum=now['VisA_minimum'].copy())
        axes = {key: np.array([-1., 0., 1., 2., 3., np.inf]) for key in older.RISK}
        axes['CP31'] = np.asarray(u.LEVELS, dtype=np.float64)
        grid = Path('.'), {'counts': {ix.TARGET: 2}}, axes
        older_grid = Path('.'), {}, axes
        offsets = np.r_[0, np.cumsum([2 * (job[0] == risk) for job in jobs], dtype=np.int64)]
        older_offsets = np.r_[0, np.cumsum([2 * (job[0] == risk) for job in older_jobs], dtype=np.int64)]
        older_index = dict(offsets=older_offsets, slots=np.arange(2, dtype=np.uint32))
        older_scan = SimpleNamespace(
            tasks=lambda: older_jobs,
            read=lambda _, job, fields: {key: old[key] if job[0] == risk else old[key][:0] for key in fields})

        def read(_, job, fields):
            return {key: now[key] if job[0] == risk else now[key][:0] for key in fields}

        with patch.object(ix.scan, 'read', read):
            a, b, cases = replay.history_mapping('VisA', grid, offsets, older_grid, older_index,
                                                 older_scan=older_scan)
            np.testing.assert_array_equal(a, [0, 1])
            np.testing.assert_array_equal(b, [0, 1])
            self.assertEqual(len(cases), 960)
            self.assertEqual(cases[0], dict(risk=risk, cp=float(u.LEVELS[0]), line=new_line,
                                           old_line=old_line, points=2))
            old['state'][1] -= 1
            with self.assertRaisesRegex(ValueError, 'complete coordinates'):
                replay.history_mapping('VisA', grid, offsets, older_grid, older_index, older_scan=older_scan)
            old['state'][1] += 1
            old['drop_both'][1] = 1
            with self.assertRaisesRegex(ValueError, 'single-deletion flags'):
                replay.history_mapping('VisA', grid, offsets, older_grid, older_index, older_scan=older_scan)
            old['drop_both'][1] = 0
            old['VisA_minimum'][1, 1] = 1
            with self.assertRaisesRegex(ValueError, 'native readings'):
                replay.history_mapping('VisA', grid, offsets, older_grid, older_index, older_scan=older_scan)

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


def history_samples(older):
    scan = replay.old_index.scan
    jobs = scan.tasks()
    rows = []
    for risk in ('MS0297', 'TM0133', 'TM0148', 'TM0177'):
        job = risk, 0, u.WIDTH
        j = jobs.index(job)
        levels = np.asarray(u.LEVELS)
        fields = (*replay.COORDINATES, *(field for dataset in ix.DS for field in replay.native_fields(dataset)))
        row = scan.read(older, job, fields)
        for cut in (.435, .435696935861624, .44):
            level = int(np.searchsorted(levels, cut))
            ix.require(levels[level] == cut, 'P49 signed historical witness cut')
            selected = []
            for old_line, line in u.HISTORY_LINES:
                pick = replay.lane_positions(row, level, old_line)
                if pick.stop > pick.start:
                    p = (pick.start + pick.stop - 1) // 2
                    selected.append((risk, level, line, int(row['state'][p]), j, p,
                                     {k: row[k][p] for k in fields if k not in replay.COORDINATES}))
            if selected:
                rows.append(selected[0])
    ix.require(rows and {row[0] for row in rows} == {'MS0297', 'TM0133', 'TM0148', 'TM0177'},
               'P49 complete witness risk coverage')
    return rows


def check_diagnostic_aliases(dataset):
    aliases = [(key, *key.split('@')) for key in ix.COLUMNS if '@' in key]
    require = ix.require
    require(len(aliases) == 8 and len(u.DIAGNOSTIC_LINES) == 16, 'P49 diagnostic columns')
    for phase in ('cal', 'test'):
        _, scores = u.read_scores(dataset, phase)
        for alias, replacement, phase_only in aliases:
            source = replacement if phase_only == phase else u.LOW_REFERENCE
            np.testing.assert_array_equal(scores[alias].view(np.uint64), scores[source].view(np.uint64))


def compare_archive(dataset, grid, older, rows, signed_input):
    check_diagnostic_aliases(dataset)
    with patch.dict(ix.library.__globals__, scan_receipt=lambda grid=None: signed_input):
        cal, test, _, parts, risks, masks = ix.library(dataset, grid)
    data = coordinates(*zip(*(row[1:4] for row in rows), strict=True))
    selected = np.asarray([ix.RISK_ID[row[0]] for row in rows])
    groups = [(j, grid[2][ix.RISK[j]], slice(a, b)) for j, a, b in ix.fold.runs(selected)]
    index = np.empty((len(parts), len(ix.REF) + len(rows)), dtype=np.uint32)
    codes = tuple(f'code{i:02d}' for i in range(len(parts)))
    current, static = {}, []
    for part, name, out in zip(parts, codes, index, strict=True):
        static_id, _ = ix.index_product(part, risks, masks, groups, data, out)
        current[name] = part.codes()
        static.append(static_id)
        np.testing.assert_array_equal(part.recover(current[name][static_id]).view(np.uint64),
                                      part.values[:, ix.STATIC_COLUMNS].view(np.uint64))
    old_record, old = replay.old_index.read_index(dataset, ('index', 'offsets', 'slots', *codes))
    old_library = replay.old_index.library(dataset, older, signals=False)
    old_parts = replay.score_alignment(old_record, old_library, dataset)
    ix.require(cal.samples == old_library[0].samples and test.samples == old_library[1].samples
               and np.array_equal(test.labels, old_library[1].labels), 'P49 signed P45 product rows')
    positions = np.asarray([int(old['offsets'][j]) + p for *_, j, p, _ in rows], dtype=np.uint32)
    replay.compare_books(dict(index=index, **current), old, parts, old_parts,
                         np.arange(len(rows), dtype=np.uint32), positions, 'P49 P45 exact witnesses')
    full_codes = list(current.values())
    tables = tuple(np.empty((len(code), len(points.point.DETAIL))) for code in full_codes)
    points.point.fill(dataset, parts, full_codes, tables, 2, False)
    denominator = replay.old_grid.h.hf.DEN[dataset]
    _, controls = points.point.refs(tables, index, denominator, dataset != u.K)
    expected = {name: np.stack([row[-1][name] for row in rows]) for name in replay.native_fields(dataset)}
    observed = [expected[dataset + suffix] for suffix in ('_counts', '_rank')]
    least = expected[dataset + '_minimum'] if controls is not None else None
    ids = index[:, len(ix.REF):]
    delta = points.point.verify_cell(tables, ids, denominator, controls, *observed, least, dataset)
    states = ix.draw.state_order(parts)
    alerts, precision = replay.boot.alerts, replay.boot.precision
    weights = [alerts.weights(part, state) for part, state in zip(parts, states, strict=True)]
    tables = [[(precision.compute(part, code, w[1]) if dataset == u.K else alerts.compute(part, code, w))]
              for part, code, w in zip(parts, full_codes, weights, strict=True)]
    den = np.stack([w[3] for w in weights])
    control = replay.joint.gather(tables, index[:, :len(ix.REF)], den)
    frozen = ix.draw.reference(dataset, ix.REF)
    for actual, k in zip(control, ([4] if dataset == u.K else [0, 1, 3]), strict=True):
        np.testing.assert_array_equal(actual, frozen[k].T)
    fixed = replay.joint.gather(tables, np.stack(static), den)
    ix.require(all(x.shape == (6, ix.draw.DRAWS) for x in fixed), 'P49 static draw coverage')
    actual = replay.joint.evaluate(ids, replay.joint.expand_ptr(tables), den, replay.joint.reference(control))
    expected = dict(zip(replay.FIELDS, ix.draw.compare_all(replay.joint.gather(tables, ids, den), control, ix.REF),
                        strict=True))
    replay.same_joint(actual, expected, 'P49 direct Python witness')
    historical = replay.JointEvidence(dataset, replay.old_grid.TAG, replay.old_index.tag(dataset), old_record)
    replay.same_joint(actual, historical.read(old['slots'][positions]), 'P49 signed P45 witness')
    print('P49 historical smoke', dataset, 'positions', len(rows), 'max native delta', max(delta),
          'paired draws', ix.draw.REPS, flush=True)


def real():
    ix.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU only')
    ix.install()
    u.verify_archive()
    histories = u.histories()
    original, tails, older = histories
    data = u.prepare(histories)
    rows = history_samples(older)
    axes = {key: (tails if key in u.TAILS else original)[2][key] for key in ix.RISK}
    for phase, dataset in u.SPLITS:
        axes[f'masks-{phase}-{dataset}'] = data.masks[phase, dataset]
        for j, key in enumerate(ix.RISK):
            axes[f'{key}-{phase}-{dataset}'] = data.risk[phase, dataset][j]
    grid = original[0], original[1], axes
    signed_input = original[0], original[1], ix.previous.load(original[0] / 'inputs.json')
    with TemporaryDirectory(prefix='lc-index-replay-', dir=ix.R / 'tmp') as folder:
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
                compare_archive(dataset, grid, older, rows, signed_input)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--prior', action='store_true')
    args = parser.parse_args()
    if args.prior:
        real()
    else:
        unittest.main(argv=[__file__], verbosity=2)
