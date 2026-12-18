"""Bounded P44 range tests, with an optional read-only smoke on completed native tiles."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import ms_population as a
import ms_ranges as ranges
import ms_results as results

h, ix, pp, scan = a.h, a.ix, a.pp, a.scan


def native_row(u, line, state, first, stop, drop_fp=None, drop_both=None):
    n = len(u)
    fields = [np.array(v, dtype) for v, dtype in zip((u, line, state),
              (np.uint16, np.uint8, np.uint16), strict=True)]
    fields += [np.asarray(v if v is not None else np.zeros(n), dtype=bool) for v in (drop_fp, drop_both)]
    row = dict(zip(a.LOC_FIELDS, fields, strict=True))
    counts = np.zeros((stop - first, len(h.LINES), len(h.FIELDS)), np.uint16)
    ui = row['u'].astype(np.int32) - first
    np.add.at(counts[:, :, h.FIELDS.index(ix.TARGET)], (ui, row['line']), 1)
    for j, k in enumerate(a.LOC_FIELDS[-2:], -2):
        np.add.at(counts[:, :, j], (ui, row['line']), row[k])
    row['counts'] = counts
    return row


def grid_with_rows(rows, axes, path=None):
    n = sum((row['counts'].sum((0, 1)) for row in rows.values()), np.zeros(len(h.FIELDS), np.uint64))
    return path, dict(counts=dict(zip(h.FIELDS, n.tolist(), strict=True))), axes


def small_population(axes, loc, weak):
    slots = np.repeat(np.arange(len(loc), dtype=np.uint32)[:, None], len(h.DS), axis=1)
    counts = np.repeat(np.repeat(np.array(weak, dtype=np.int16)[:, None, None],
                       len(h.DS), axis=1), len(pp.FIELDS), axis=2)
    r = pp.Population(np.asarray(loc, np.uint32), slots, counts)
    a.attach_axes(r, (None, {}, axes))
    r.route = np.arange(r.n)
    return r


class RangesTest(unittest.TestCase):
    def test_combined_axis_and_empty_tiles(self):
        axes = {key: np.array([0., .5, 1.0, np.inf]) for key in h.RISK}
        axes[h.CP] = np.arange(16_398, dtype=float)
        jobs = [(h.RISK[0], 0, 4), (h.RISK[3], 0, 4), (h.RISK[4], 0, 4)]
        rows = dict(zip(jobs, (native_row([1], [7], [3], 0, 4), native_row([], [], [], 0, 4),
                              native_row([0, 1], [2, 3], [0, 1], 0, 4, [1, 1], [0, 1])), strict=True))
        grid = grid_with_rows(rows, axes)
        offsets = np.array([0, 1, 1, 3], np.int64)

        with patch.object(scan, 'tasks', return_value=jobs), patch.object(scan, 'read', side_effect=lambda _, job, __: rows[job]):
            loc, counts = a.locate(grid, offsets)
            _, again = a.locate(grid, offsets, with_positions=False)
            np.testing.assert_array_equal(counts, again)
            self.assertEqual(loc.dtype, np.uint32)
            np.testing.assert_array_equal(loc[:, 0], [1, 65_592, 65_593])
            self.assertRaises(ValueError, a.locate, grid, np.array([0, 1, 2, 3], np.int64))
        r = small_population(axes, loc, [700, 1100, 1160])
        self.assertEqual(ranges.position(r, 4, 2, 0., 0.), 1)
        self.assertEqual(ranges.position(r, 4, 2, 0., .5), -1)
        self.assertEqual(ranges.position(r, 3, 2, 0., 0.), -1)

    def test_rectangles_floor_omissions_and_fp64_endpoints(self):
        axis = np.array([0., .5, 1., np.inf])
        axes = {key: axis for key in (h.CP, *h.RISK)}
        r = small_population(axes, [[1, 2, 1, 1, 1], [1, 2, 2, 1, 1], [2, 2, 1, 1, 0]],
                             [1151, 1155, 1100])
        rows = list(ranges.rectangles(r, 0, 2, r.pos))
        by_key = {(j['scope'], j['over'], j['method']): j for j in rows}
        self.assertEqual(by_key['full', -1, 'cells']['cells'], 2)
        self.assertEqual(by_key['full', 1100, 'area']['eligible'], 2)
        self.assertEqual(by_key['drop_both', -1, 'cells']['eligible'], 2)
        self.assertEqual(by_key['full', 1150, 'scaled_width']['minimum'], 1151)
        self.assertEqual(ranges.simple(1., np.nextafter(1., np.inf)), np.nextafter(1., np.inf))
        self.assertEqual(ranges.position(r, 0, 2, np.nextafter(.5, np.inf), np.nextafter(.5, np.inf)), -1)

    def test_signed_arrays_and_verify_drift(self):
        axes = {key: np.array([0., 1.]) for key in (h.CP, *h.RISK)}
        r = small_population(axes, [[0, 2, 1, 0, 0]], [1111])
        zeros = np.zeros(1)
        fields = dict(loc=r.loc, slots=r.slots, counts=r.counts, route=r.route,
                      n_high=zeros, n_upper=zeros, score=r.shared, weak=r.weak,
                      radius=r.radius, strict_width=r.robust)
        with TemporaryDirectory(prefix='unit-', dir=ranges.SCRATCH) as folder:
            temporary = Path(folder)
            root = temporary / 'published'
            root.mkdir()
            arrays = {k: v.astype(ranges.DTYPES[k]) for k, v in fields.items()}
            files = {k: ranges.checked_array(temporary, root / (k + '.npy'), v, False) for k, v in arrays.items()}
            metadata = {'test': 'layout'}
            h.s.rs.fixed(root / 'accepted.json', dict(spec=metadata, files=files, summary={'positions': 1}), False)
            with patch.object(ranges, 'ROOT', root), patch.object(ranges, 'spec', return_value=metadata):
                _, loaded = ranges.read(['loc', 'weak'])
                self.assertFalse(loaded['loc'].flags.writeable)
                self.assertEqual(loaded['weak'].item(), 1111)
                self.assertEqual(ranges.checked_array(temporary, root / 'weak.npy', arrays['weak'], True), files['weak'])
                self.assertRaises(ValueError, ranges.checked_array, temporary, root / 'weak.npy',
                                  arrays['weak'] + 1, True)
                self.assertFalse((temporary / 'weak.npy').exists())

    def test_bounded_bitmaps(self):
        counts = np.full((2, len(pp.FIELDS)), 1000, np.int16)
        counts[:, pp.FIELDS.index('only_fp')] = 0
        against = np.full((2, len(h.REF)), 1000, np.int16)
        bitmaps = np.zeros((2, 250), np.uint8)
        bitmaps[:, :125] = 255
        tiles = dict(counts=counts, against=against, mask=bitmaps)

        def read_tile(i):
            return {key: value[i:i + 1] for key, value in tiles.items()}

        with patch.object(a.replay, 'SurfaceJoint', return_value=SimpleNamespace(tile=read_tile)), \
             patch.object(a.joint, 'sizes', return_value=[(0, 1), (1, 2)]):
            np.testing.assert_array_equal(a.validated_counts(h.V, {'distinct': 2}), counts)
            bitmaps[1, 0] = 0
            self.assertRaises(ValueError, a.validated_counts, h.V, {'distinct': 2})

    def test_fixed_window_queries_keep_missing_endpoints(self):
        axes = {key: np.array([1.25, 1.26, 1.265, 1.295, 1.30, 1.305, np.inf]) for key in h.RISK}
        axes[h.CP] = np.asarray((*results.CP_LEVELS, np.inf))
        r = small_population(axes, [[0, 2, 1, 1, 1]], [1101])
        windows = list(results.window_points(r))
        self.assertEqual(len(windows), 33)
        self.assertEqual(sum(w[0] == 'P39-window-center' for w in windows), 9)
        self.assertEqual(sum(w[-1] >= 0 and w[0] == 'P39-window-center' for w in windows), 1)
        missing = [w[:-1] for w in windows if w[-1] < 0]
        with patch.object(results, 'cases', return_value=iter([{'position': 0, 'test_extra': 11}])):
            rows = list(results.representatives(r, {}, missing))
        self.assertEqual(rows[0]['status'], 'full')
        self.assertTrue(all(row['status'] == 'outside_full' and row['position'] == -1
                            and row['test_extra'] == '' for row in rows[1:]))
        for floor in (1080, 1100, 1120, 1130, 1150):
            self.assertIn(floor, results.THRESHOLD_FLOORS)


    def test_ranges_and_results_publish_recheck(self):
        axes = {key: np.array([1.26, 1.30, np.inf]) for key in h.RISK}
        axes[h.CP] = np.asarray((*results.CP_LEVELS, np.inf))
        for i, (phase, d) in enumerate(h.SPLITS):
            for key in h.RISK:
                axes[f'{key}-{phase}-{d}'] = axes[key][[i % 2]]
            axes[f'{h.CP}-{phase}-{d}'] = axes[h.CP][[i % 3]]
        jobs = [(key, 0, 4) for key in h.RISK]
        rows = {job: native_row([], [], [], 0, 4) for job in jobs}
        rows[jobs[0]] = native_row([0, 0, 1], [2, 2, 2], [0, 1, 0], 0, 4, [1, 1, 1], [1, 1, 0])
        for row in rows.values():
            n = len(row['u'])
            for d in h.DS:
                row[d + '_counts'] = np.zeros((n, 7))
                row[d + '_rank'] = np.zeros((n, 6))
                if d != h.K:
                    row[d + '_minimum'] = np.zeros((n, 3))
        grid = grid_with_rows(rows, axes)
        offsets = np.array([0, 3, 3, 3, 3, 3], dtype=np.int64)

        def observed(d, requested):
            self.assertEqual(tuple(requested), ('counts', 'against'))
            return {'unique': r.n}, dict(counts=r.counts[:, h.DS.index(d)],
                                         against=np.repeat(r.weak[:, None], len(h.REF), axis=1))

        with TemporaryDirectory(prefix='pipeline-', dir=ranges.SCRATCH) as folder:
            root = Path(folder) / 'ranges'
            out = Path(folder) / 'tables'
            root.mkdir()
            with patch.object(scan, 'open_grid', return_value=grid), patch.object(scan, 'tasks', return_value=jobs), \
                 patch.object(scan, 'read', side_effect=lambda _, job, __: rows[job]), \
                 patch.object(ranges, 'ROOT', root), patch.object(ranges, 'OUT', out), \
                 patch.object(ranges, 'spec', return_value={'test': 'pipeline'}), \
                 patch.object(ranges.points, 'check', return_value=({'design': {'points': 3}}, ())), \
                 patch.object(results, 'OUT', out), patch.object(results, 'PROOF', Path(folder) / 'report.json'), \
                 patch.object(a.joint, 'read', side_effect=observed):
                loc, native = a.locate(grid, offsets)
                r = small_population(axes, loc, [1151, 1100, 999])
                r.native, r.offsets, r.prior, r.sources = native, offsets, [dict(matched=3)], {}
                with patch.object(a, 'population', return_value=r):
                    ranges.ranges(False)
                    ranges.ranges(True)
                restored = results.source()
                np.testing.assert_array_equal(restored.loc, loc)
                np.testing.assert_array_equal(restored.offsets, offsets)
                results.publish(False)
                results.publish(True)
                table = h.csv_rows(out / 'representatives.csv')
                self.assertEqual(sum(row['sample'] == 'P39-window-center' for row in table), 9)
                self.assertEqual({row['status'] for row in table}, {'full', 'outside_full'})


def smoke():
    """Use completed P44 native tiles at the designated CP, even before full scan acceptance."""
    folder = a.run_dir(h.TAG)
    base = h.load(folder / 'inputs.json')
    stamp = scan.check()
    assert base['run'] == folder.name and base['stamp'] == stamp
    assert base['axes'] == h.hashfile(folder / 'axes.npz')
    with np.load(folder / 'axes.npz', allow_pickle=False) as material:
        axes = {k: material[k] for k in material.files}
    u = np.searchsorted(axes[h.CP], results.CP_LEVELS[1])
    jobs = [job for job in scan.tasks(axes) if job[1] <= u < job[2]]
    assert len(jobs) == len(h.RISK)
    tile_paths = {scan.name(*job): folder / 'surface' / scan.name(*job) / 'accepted.json' for job in jobs}
    proof = dict(stamp=stamp, receipts={key: h.hashfile(path) for key, path in tile_paths.items()})
    minimal = folder, proof, axes
    rows = {job: scan.read(minimal, job, (*a.LOC_FIELDS, 'counts')) for job in jobs}
    offsets = np.r_[np.int64(0), np.cumsum([len(row['u']) for row in rows.values()], dtype=np.int64)]
    grid = grid_with_rows(rows, axes, folder)
    with patch.object(scan, 'tasks', return_value=jobs), \
         patch.object(scan, 'read', side_effect=lambda _, job, __: rows[job]):
        loc, tally = a.locate(grid, offsets)
    keys, high = ranges.rect.high_codes(axes, h.RISK, h.SPLITS, h.CP, loc, h.EIDS)
    cp = np.concatenate([axes[f'{h.CP}-{p}-{d}'] for p, d in h.SPLITS])
    for zi, risk in enumerate(h.RISK):
        z = np.concatenate([axes[f'{risk}-{p}-{d}'] for p, d in h.SPLITS])
        for i in np.linspace(offsets[zi], offsets[zi + 1] - 1, 9, dtype=np.int64):
            axis, line, state = loc[i, :3]
            use_high = z >= axes[risk][state]
            use_upper = use_high & (cp >= axes[h.CP][axis - zi * len(axes[h.CP])])
            assert int(high[i]) == int(use_high.sum()) and int(keys[i, 2]) == int(use_upper.sum())
            base_id = int(np.max(h.EIDS)) + 2
            active = 0
            for branch, used in enumerate((np.any(~use_high), np.any(use_upper), np.any(use_high & ~use_upper))):
                active = active * base_id + (int(h.EIDS[line, branch]) + 1 if used else 0)
            assert keys[i, 0] == active
        print('native smoke', risk, scan.name(*jobs[zi]), int(offsets[zi + 1] - offsets[zi]),
              'combined_axis', int(loc[offsets[zi], 0]), 'accepted', proof['receipts'][scan.name(*jobs[zi])])
    print('native smoke passed', stamp, int(offsets[-1]), int(tally[..., h.FIELDS.index(ix.TARGET)].sum()),
          'exact direct action probes', len(h.RISK) * 9)


if __name__ == '__main__':
    if sys.argv[1:] == ['--sample']:
        smoke()
    else:
        ranges.SCRATCH.mkdir(parents=True, exist_ok=True)
        unittest.main()
