"""Test replay indexing, closed thresholds and signed archive rejection."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import rb_extract as ex


class TestReplay(unittest.TestCase):
    def test_split_counts_keep_ties_and_outer_bounds(self):
        axis = {'joint': np.array([-2., 1., 4., np.inf])}
        for d in ex.DS:
            axis['cal-' + d] = np.array([1., -2., 1.])
            axis['test-' + d] = np.array([4., 1.])
        values = ex.point_axes(axis, np.array([0, 1, 2, 3]))
        np.testing.assert_array_equal(values['left'], [-np.inf, -2., 1., 4.])
        np.testing.assert_array_equal(values['right'], [-2., 1., 4., np.inf])
        np.testing.assert_array_equal(values['cal_U'], [[3] * 3, [2] * 3, [0] * 3, [0] * 3])
        np.testing.assert_array_equal(values['test_U'], [[2] * 3, [2] * 3, [1] * 3, [0] * 3])
        np.testing.assert_array_equal(values['U'], [15, 12, 3, 0])
        empty = ex.point_axes(axis, np.empty(0, np.int64))
        self.assertEqual(empty['cal_U'].shape, (0, 3))

    def test_segments_replay_all_panels_and_thresholds(self):
        segments = np.array([[0, 0, 0, 3], [0, ex.RAW, 1, 2], [0, ex.FULL, 2, 2],
                             [1, ex.RAW, 2, 2]], dtype=np.uint16)
        axis = {'joint': np.array([-2., 1., 4., np.inf]), 'fixed': np.array([0, 2, 2, 3])}
        counts = np.zeros((2, len(ex.PANEL)), np.uint16)
        counts[0, [0, ex.RAW, ex.FULL]] = [4, 2, 1]
        counts[1, ex.RAW] = 1
        runs = (counts > 0).astype(np.uint16)
        totals = dict(zip(ex.PANEL, counts.sum(0), strict=True), states=8)
        expected = 1 | (1 << ex.RAW) | (1 << ex.FULL)
        bitmap = np.array([[1, expected, expected, 1],
                           [0, 1 << ex.RAW, 1 << ex.RAW, 0]], dtype=np.uint32)
        np.testing.assert_array_equal(ex.interval_points(segments, 4, ex.RAW), [1, 2, 6])
        ex.verify_segments(segments, counts, runs, bitmap, axis, 2, totals)
        with self.assertRaisesRegex(ValueError, 'fixed bitmap'):
            ex.verify_segments(segments, counts, runs, bitmap ^ 1, axis, 2, totals)
        split = np.array([[0, 0, 0, 1], [0, 0, 2, 3], *segments[1:]], dtype=np.uint16)
        with self.assertRaisesRegex(ValueError, 'maximality'):
            ex.verify_segments(split, counts, runs, bitmap, axis, 2, totals)

    def test_native_counts_do_not_cross_direction_boundaries(self):
        step = np.array([0, 2, 4, 7], dtype=np.int32)
        alarms = np.repeat(np.arange(4, dtype=np.int16)[:, None], len(ex.COUNTS), axis=1)
        np.testing.assert_array_equal(
            ex.decode_counts(step, alarms, 2, 4, np.array([0, 2, 3, 4, 6, 7])),
            alarms[[0, 1, 1, 2, 2, 3]])
        shifted = step + np.array([0, 0, 1, 0], dtype=np.int32)
        with self.assertRaisesRegex(ValueError, 'count runs'):
            ex.decode_counts(shifted, alarms, 2, 4, np.array([0]))

    def test_read_binds_receipt_and_file(self):
        with TemporaryDirectory() as scratch:
            root = Path(scratch)
            name = 'RB0001'
            path = root / (name + '.npz')
            np.savez_compressed(path, **{key: np.array([1]) for key in ex.FIELDS})
            design = {'fixture': True}
            rec = dict(sha256=ex.hashfile(path), bytes=path.stat().st_size, states=1, segments=1,
                       source={})
            header = path.with_suffix('.json')
            header.write_text(ex.json.dumps(dict(**rec, name=name, design=ex.t.digest(design))))
            receipt = dict(design=design, grid={name: dict(**rec, receipt=ex.hashfile(header))})
            with patch.object(ex, 'DEST', root):
                self.assertEqual(tuple(ex.read(name, receipt, ('state',))), ('state',))
                with path.open('ab') as out:
                    out.write(b'changed')
                with self.assertRaisesRegex(ValueError, 'archive hash'):
                    ex.read(name, receipt)
                header.write_text('{}')
                with self.assertRaisesRegex(ValueError, 'receipt hash'):
                    ex.read(name, receipt)


if __name__ == '__main__':
    unittest.main()
