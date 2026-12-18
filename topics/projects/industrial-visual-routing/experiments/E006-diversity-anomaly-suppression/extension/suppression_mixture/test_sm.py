"""CPU tests for the P48 mask product, native routing and P32 state reconciliation."""
import pickle
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import sm_grid as u
import sm_probe as probe
import sm_run as scan


class SuppressionMixtureTest(unittest.TestCase):
    def test_inventory(self):
        self.assertEqual(u.TOTAL, 808454400)
        self.assertEqual(scan.tasks(), [(risk, 0, 79) for risk in u.RISK])
        self.assertEqual(u.RISK[:3], ('MS0296', 'MS0297', 'MS0298'))
        self.assertEqual([m.kind for m in u.MASKS], ['CP47'] * 38 + ['CP48'] * 38 + ['CP30'] * 3)
        self.assertEqual([u.prior_name('MS0298', j) for j in range(76, 79)], list(u.CP30))
        self.assertEqual(len(u.HISTORY_LINES), 42)
        self.assertEqual(len(set(old for old, _ in u.HISTORY_LINES)), 42)
        self.assertEqual([u.TRIPLES[j][2] for _, j in u.HISTORY_LINES[:7]], list(u.BACKGROUNDS[:7]))
        self.assertEqual(scan.overlap_totals(), dict(prior=9954, prior_states=163245600))
        self.assertEqual([row['mask'] for row in u.mask_labels()], [f'SMM{i + 1:03}' for i in range(79)])
        self.assertEqual([tuple(u.COLUMNS[c] for c in triple) for triple in u.ACTIONS], list(u.TRIPLES))
        self.assertIs(pickle.loads(pickle.dumps(scan.tile_task)), scan.tile_task)
        self.assertIs(u.h.Library.__init__.__globals__['Product'], u.h.Product)

    def test_mask_exact_boundary(self):
        rows = np.empty((3 * u.WIDTH, len(u.CODES)), np.float64)
        for i, spec in enumerate(u.MASKS):
            cut = spec.threshold
            rows[3*i:3*i+3] = np.nextafter(cut, -np.inf)
            rows[3*i:3*i+3, u.CODES.index(spec.kind)] = [np.nextafter(cut, -np.inf), cut,
                                                         np.nextafter(cut, np.inf)]
        cube = dict(zip(u.CODES, rows.T, strict=True))
        actual = u.masks(cube)
        self.assertEqual(actual.dtype, np.bool_)
        self.assertEqual(actual.shape, (237, 79))
        for i, spec in enumerate(u.MASKS):
            expected = [float(x) >= spec.threshold for x in cube[spec.kind]]
            np.testing.assert_array_equal(actual[:, i], expected)
            np.testing.assert_array_equal(actual[3*i:3*i+3, i], [False, True, True])

    def test_native_routes_and_recalibrates_every_direction(self):
        rng = np.random.default_rng(48)
        cal, test = (rng.integers(-24, 24, (size, len(u.ENDPOINTS))) / 8. for size in (43, 30))
        risks = tuple(rng.integers(0, 7, len(score)).astype(np.float64) for score in (cal, test))
        masks = tuple(rng.random(len(score)) > .5 for score in (cal, test))
        y = np.resize(np.asarray([0, 1, 2], np.int8), len(test))
        item = dict(indices=(np.arange(len(cal)), np.arange(len(test))), y=y, scores=(cal, test), c=masks)
        axis = np.r_[np.unique(np.concatenate(risks)), np.inf]
        signals = dict(zip((('cal', u.V), ('test', u.V)), risks, strict=True))
        part_type = u.Library.__init__.__globals__['Product']
        native = part_type(u.V, item, signals, axis)
        dc = np.zeros((len(u.LINES), len(axis), 7), np.int16)
        dr = np.zeros((len(u.LINES), len(axis), 6), np.longdouble)
        self.assertTrue(native.update(1, dc, dr))
        for line, triple in enumerate(u.TRIPLES):
            lo, upper, bg = [u.ENDPOINTS.index(arm) for arm in triple]
            for j, cut in enumerate(axis):
                a, b = (scores[np.arange(len(z)), np.where(z < cut, lo, np.where(mask, upper, bg))]
                        for scores, z, mask in zip((cal, test), risks, masks, strict=True))
                boundary = np.sort(a)[(95 * len(a) + 99) // 100 - 1]
                alarm = b > boundary
                expected = [np.count_nonzero(alarm & subset) for subset in (y == 1, y == 0, y > 0)]
                np.testing.assert_array_equal(native.cnt[line, j, :3], expected)

    def test_compressed_p32_decisions_and_closed_flag_intervals(self):
        old = np.array([[0x2, 0x4, 0x8, 0x800000],
                        [0x10, 0x20, 0x40, 0x800001],
                        [0x10, 0x20, 0x40, 0x800000]], dtype=np.uint32)
        expected = np.array([0x008004002800000, 0x040020010800001, 0x040020010800000], np.uint64)
        np.testing.assert_array_equal(probe.encode_decisions(old), expected)
        actual = dict(change=np.array([0, 1, 2, 4, 5], np.uint32),
                      decisions=expected[[0, 0, 1, 1, 2]],
                      conditions=np.array([1, 0, 128, 0, 128], np.uint16))
        old_starts = np.array([0, 2, 5], np.uint32)
        segments = np.array([[0, 9, 0, 0], [0, 16, 2, 3], [0, 16, 5, 5]], np.uint16)
        probe.compare_decisions(actual, old_starts, old, 6, 'synthetic')
        flags = probe.compare_conditions(actual, segments, list(range(9, 19)), 6, 'synthetic')
        np.testing.assert_array_equal(np.flatnonzero(flags & 128), [2, 3, 5])
        with self.assertRaises(ValueError):
            probe.compare_decisions(actual, np.array([0, 1, 5], np.uint32), old, 6, 'synthetic')
        with self.assertRaises(ValueError):
            probe.compare_conditions(actual, segments[:-1], list(range(9, 19)), 6, 'synthetic')

    def test_verified_tile_reader_retains_mask_line_state_order(self):
        risk = u.RISK[0]
        levels, directions = u.WIDTH, len(u.TRIPLES)
        axis = np.array([1., 2., 3., np.inf])
        size = len(axis)
        offsets = np.arange(0, levels * directions * size, size, dtype=np.uint32)
        mark = (5 * directions + 7) * size + 2
        change = np.sort(np.r_[offsets, np.uint32(mark), np.uint32(mark + 1)])
        at = np.searchsorted(change, mark)
        conditions = np.zeros(len(change), np.uint16)
        conditions[at] = 129 | 256
        decisions = np.zeros(len(change), np.uint64)
        decisions[at] = (u.p.ALL << 48) | u.h.ev.FULL
        counts = np.zeros((levels, directions, len(u.FIELDS)), np.uint16)
        for name in ('all12', 'raw', 'spare_iso_omit', 'drop_fp'):
            counts[5, 7, u.FIELDS.index(name)] = 1
        row = dict(u=np.array([5], np.uint16), line=np.array([7], np.uint8),
                   state=np.array([2], np.uint16), counts=counts, change=change,
                   conditions=conditions, decisions=decisions, drop_fp=np.array([True]),
                   drop_both=np.array([False]), shared=axis)
        info = scan.inspect(row, size)
        self.assertEqual(info['states'], levels * directions * size)
        self.assertEqual(info['spare_iso_omit'], 1)
        with TemporaryDirectory(prefix='p48-test-', dir=u.R / 'tmp') as scratch:
            base = Path(scratch)
            folder = base / 'signals' / risk
            proof = u.p.compress(folder / 'cells.npz', row, False)
            receipt = folder / 'accepted.json'
            u.s.rs.fixed(receipt, dict(key=risk, stamp='test', archive=proof), False)
            grid = base, dict(stamp='test', receipts={risk: u.hashfile(receipt)}), {risk: axis}
            result = scan.read(grid, (risk, 0, levels))
            for key in row:
                np.testing.assert_array_equal(result[key], row[key])
            with self.assertRaises(ValueError):
                scan.read((base, grid[1], {risk: axis + 1}), (risk, 0, levels))


if __name__ == '__main__':
    unittest.main()
