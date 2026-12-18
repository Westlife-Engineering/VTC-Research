"""P48 synthetic indexing and bounded CPU witnesses from the signed P32 archive."""
from argparse import ArgumentParser
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import sm_grid as u
import sm_index as ix
import sm_points as points
import sm_replay as replay


def coordinates(mask, line, state):
    return dict(u=np.asarray(mask, np.uint16), line=np.asarray(line, np.uint8),
                state=np.asarray(state, np.uint16))


class SuppressionMixtureIndexTest(unittest.TestCase):
    def test_sparse_full_width_index_preserves_all_fp64_scores(self):
        rng = np.random.default_rng(48)
        values = rng.choice(np.array([0., -0., .5, np.nextafter(.5, 1.), 1.]), (24, len(ix.COLUMNS)))
        seq = np.arange(len(values))[::-1]
        risks = rng.choice([-1., 0., 1.], (len(ix.RISK), len(seq)))
        masks = rng.integers(0, 2, (len(seq), u.WIDTH), dtype=bool)
        axis = np.array([-1., 0., 1., np.inf])
        masks[:, -1] = masks[:, 0]
        data = coordinates([0, 0, 36, 78, 78], [0, 47, 8, 0, 47], [1, 3, 0, 1, 3])
        part = ix.fold.Product('fixture', seq, 7, values, ix.fold.canonical(values), None, [], [], {})
        out = np.full(len(ix.REF) + len(data['u']), np.iinfo(np.uint32).max, dtype=np.uint32)
        static, probes = ix.index_product(part, risks, masks, [(0, axis, slice(0, len(data['u'])))], data, out)
        with TemporaryDirectory(prefix='sm-index-unit-', dir=ix.R / 'tmp') as folder:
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
        rows = {jobs[0][0]: coordinates([78], [47], [1]), jobs[1][0]: coordinates([], [], []),
                jobs[2][0]: coordinates([0, 2], [5, 0], [0, 2])}
        grid = Path('.'), {'counts': {ix.TARGET: 3}}, {job[0]: np.array([-1., 0., np.inf]) for job in jobs}
        scan = SimpleNamespace(read=lambda _, job, fields: {key: rows[job[0]][key] for key in fields})
        collect = ix.bind(ix.positions, dict(ix.positions.__globals__, scan=scan))
        offsets, positions = collect(grid, jobs, 3)
        np.testing.assert_array_equal(offsets, [0, 1, 1, 3])
        np.testing.assert_array_equal(positions['u'], [78, 0, 2])
        rows[jobs[0][0]]['u'][0] = 79
        with self.assertRaisesRegex(ValueError, 'point bounds'):
            collect(grid, jobs, 3)
        rows[jobs[0][0]]['u'][0] = 78
        rows[jobs[2][0]]['u'][:] = (2, 0)
        with self.assertRaisesRegex(ValueError, 'point order'):
            collect(grid, jobs, 3)

    def test_p32_overlap_covers_every_axis_and_rejects_changes_in_either_direction(self):
        t, _, _, _ = replay.archived_replay.fold.binding('P32')
        jobs = ix.scan.tasks()
        risk = jobs[0][0]
        old_line, new_line = u.HISTORY_LINES[0]
        name, axis = replay.history_axis(t, risk, 0)
        now = coordinates([0, 0], [new_line, new_line], [2, 4])
        now.update(drop_fp=np.ones(2, np.uint8), drop_both=np.zeros(2, np.uint8),
                   VisA_counts=np.zeros((2, 7), np.int64), VisA_rank=np.zeros((2, 6)),
                   VisA_minimum=np.zeros((2, 3)))
        old = dict(loc=np.array([[axis, old_line, 2, 1, 0], [axis, old_line, 4, 1, 0]], np.int32),
                   slots=np.arange(2, dtype=np.uint32), expected=np.zeros((2, 13)), least=np.zeros((2, 3)))
        grid = Path('.'), {'counts': {ix.TARGET: 2}}, {}
        offsets = np.array([0, *([2] * len(jobs))], dtype=np.int64)

        def read(_, job, fields):
            return {key: now[key] if job[0] == risk else now[key][:0] for key in fields}

        with patch.object(ix.scan, 'read', read):
            a, b, cases = replay.history_mapping('VisA', grid, offsets, t, old)
            np.testing.assert_array_equal(a, [0, 1])
            np.testing.assert_array_equal(b, [0, 1])
            self.assertEqual(cases[0], dict(risk=risk, mask=0, axis=name, points=2))
            self.assertEqual(len(cases) * len(u.HISTORY_LINES), 9954)
            old['loc'][1, 2] -= 1
            with self.assertRaisesRegex(ValueError, 'complete coordinates'):
                replay.history_mapping('VisA', grid, offsets, t, old)
            old['loc'][1, 2] += 1
            old['loc'][1, 4] = 1
            with self.assertRaisesRegex(ValueError, 'omission flags'):
                replay.history_mapping('VisA', grid, offsets, t, old)
            old['loc'][1, 4] = 0
            old['least'][1, 1] = 1
            with self.assertRaisesRegex(ValueError, 'native metrics'):
                replay.history_mapping('VisA', grid, offsets, t, old)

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


def sample_positions(t, signed):
    risk = 'MS0298'
    loc = signed['loc']
    rows = []
    for mask in (0, 38, *range(76, 79)):
        _, axis = replay.history_axis(t, risk, mask)
        a, b = np.searchsorted(loc[:, 0], (axis, axis + 1))
        candidates = []
        for old_line, line in u.HISTORY_LINES:
            c, d = np.searchsorted(loc[a:b, 1], (old_line, old_line + 1))
            if c < d:
                p = a + (c + d - 1) // 2
                candidates.append((risk, mask, line, int(loc[p, 2]), int(p)))
        if candidates:
            use = np.unique(np.linspace(0, len(candidates) - 1, min(len(candidates), 3), dtype=np.int64))
            rows.extend(candidates[i] for i in use)
    ix.require(rows, 'P48 signed P32 small historical witness')
    return rows


def compare_archive(dataset, grid, summary, score_receipt):
    codes = tuple(f'code{i:02d}' for i in range(len(score_receipt[2]['datasets'][dataset]['cats'])))
    fields = ('index', 'loc', 'expected', 'least', 'slots', *codes, *replay.FIELDS)
    _, t, _, columns, record, old = replay.archived_index(dataset, fields)
    rows = sample_positions(t, old)
    sentinel = np.asarray([row[-1] for row in rows], dtype=np.uint32)
    with patch.dict(ix.library.__globals__, scan_receipt=lambda grid=None: score_receipt):
        cal, test, _, parts, risks, masks = ix.library(dataset, grid)
    data = coordinates(*zip(*(row[1:4] for row in rows), strict=True))
    group = [(ix.RISK_ID[rows[0][0]], grid[2][rows[0][0]], slice(0, len(rows)))]
    index = np.empty((len(parts), len(ix.REF) + len(rows)), dtype=np.uint32)
    current, static = {}, []
    for part, name, out in zip(parts, codes, index, strict=True):
        static_id, _ = ix.index_product(part, risks, masks, group, data, out)
        current[name] = part.codes()
        static.append(static_id)
        np.testing.assert_array_equal(part.recover(current[name][static_id]).view(np.uint64),
                                      part.values[:, ix.STATIC_COLUMNS].view(np.uint64))
    before_cal, before_test, order = ix.fold.scores(t, dataset, columns)
    old_parts = ix.fold.products(before_cal, before_test, order)
    old_parts = replay.score_alignment(record['spec'], (before_cal, before_test, order, old_parts), dataset)
    ix.require(cal.samples == before_cal.samples and test.samples == before_test.samples
               and np.array_equal(test.labels, before_test.labels), 'P48 signed P32 product rows')
    replay.compare_books(dict(index=index, **current), old, parts, old_parts,
                         np.arange(len(rows), dtype=np.uint32), sentinel, 'P48 P32 exact witnesses')
    full_codes = list(current.values())
    products = tuple(np.empty((len(code), len(points.point.DETAIL))) for code in full_codes)
    points.point.fill(dataset, parts, full_codes, products, 2, False)
    denominator = summary.DEN[dataset]
    _, controls = points.point.refs(products, index, denominator, dataset != u.K)
    expected = old['expected'][sentinel]
    least = old['least'][sentinel] if controls is not None else None
    ids = index[:, len(ix.REF):]
    delta = points.point.verify_cell(products, ids, denominator, controls,
                                     expected[:, :7], expected[:, 7:], least, dataset)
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
    static_draw = replay.joint.gather(tables, np.stack(static), den)
    ix.require(all(x.shape == (6, ix.draw.DRAWS) for x in static_draw), 'P48 static draw coverage')
    actual = replay.joint.evaluate(ids, replay.joint.expand_ptr(tables), den, replay.joint.reference(control))
    expected = dict(zip(replay.FIELDS, ix.draw.compare_all(replay.joint.gather(tables, ids, den), control, ix.REF),
                        strict=True))
    replay.same_joint(actual, expected, 'P48 direct Python witness')
    replay.same_joint(actual, {name: old[name][old['slots'][sentinel]] for name in replay.FIELDS},
                      'P48 signed P32 witness')
    print('P48 historical smoke', dataset, 'positions', len(rows), 'max native delta', max(delta),
          'paired draws', ix.draw.REPS, flush=True)


def real():
    ix.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU only')
    ix.install()
    from verification.archived import install
    install()
    histories = u.histories()
    data = u.prepare(histories)
    original, tails = histories[:2]
    axes = {key: (tails if key in u.TAILS else original)[2][key] for key in ix.RISK}
    for phase, dataset in u.SPLITS:
        axes[f'masks-{phase}-{dataset}'] = data.masks[phase, dataset]
        for j, key in enumerate(ix.RISK):
            axes[f'{key}-{phase}-{dataset}'] = data.risk[phase, dataset][j]
    grid = original[0], original[1], axes
    score_receipt = original[0], original[1], ix.previous.load(original[0] / 'inputs.json')
    with TemporaryDirectory(prefix='sm-index-replay-', dir=ix.R / 'tmp') as folder:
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
                compare_archive(dataset, grid, u.h.hf, score_receipt)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--prior', action='store_true')
    args = parser.parse_args()
    if args.prior:
        real()
    else:
        unittest.main(argv=[__file__], verbosity=2)
