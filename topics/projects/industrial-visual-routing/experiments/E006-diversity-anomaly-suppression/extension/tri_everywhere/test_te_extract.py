"""Synthetic coverage for P33's point selection and native P29 readouts."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

import te_extract as ext


class ExtractTest(unittest.TestCase):
    def setUp(self):
        self.first = 72
        self.stop = 74
        self.axes = {'joint': np.array([1., 2., 3., np.inf])}
        for d, axis in zip(ext.t.DS, ([1., 3., np.inf], [2., np.inf], [1., 2., 3., np.inf]),
                           strict=True):
            self.axes[d] = np.array(axis)
        self.mapping = ext.native_indices(self.axes)
        self.lines = np.array([0, 0, 1, 2, 3], np.uint16)
        self.states = np.array([0, 1, 3, 2, 1], np.uint16)
        self.keep = np.array([0, 1, 1, 0, 1], bool)
        self.strict = np.array([3, 1, 4], np.uint16)
        self.diagnoses = np.ones((len(self.lines), len(ext.t.co.FILTERS)), bool)
        self.diagnoses[:, -1] = self.keep
        bits = np.array([0, 3, 1, 0, 4], np.uint16)
        self.f = dict(line=self.lines, state=self.states, diagnoses=self.diagnoses, strict=bits)
        line = np.array([self.first, self.first + 1, ext.t.COUNT + self.first + 1])
        self.points = line * len(self.axes['joint']) + self.states[self.keep]
        for field, (d, width, dtype) in ext.READOUTS.items():
            native = len(self.axes[d])
            self.f[field] = np.arange(4 * native * width, dtype=dtype).reshape(4, native, width)
        self.f[ext.MINIMA[0]] = np.array([[2., 1., .1], [1., 2., .2], [2., 0., .3]])
        self.f[ext.MINIMA[1]] = np.array([[3., 2., .2], [2., 1., .3], [3., 1., .4]])

    def values(self):
        return ext.shard_values(self.f, self.first, self.stop, self.axes, self.mapping,
                                self.points, self.strict)

    def test_native_axes_and_already_filtered_minima(self):
        got = self.values()
        # At a joint threshold of 2, VisA is already in the native cell ending at 3,
        # while MVTec is still in its first native cell.
        for field, (d, _, _) in ext.READOUTS.items():
            ix = {ext.t.V: [1, 2, 1], ext.t.M: [0, 1, 0], ext.t.K: [1, 3, 1]}[d]
            np.testing.assert_array_equal(got[field], self.f[field][[0, 1, 3], ix])
        for field in ext.MINIMA:
            np.testing.assert_array_equal(got[field], self.f[field])

    def test_rejects_coordinate_strict_and_minima_mismatch(self):
        self.points[0] -= 1
        with self.assertRaisesRegex(ValueError, 'raw point coverage'):
            self.values()
        self.points[0] += 1
        self.strict[0] ^= np.uint16(1 << 4)
        with self.assertRaisesRegex(ValueError, 'strict bits versus panel cuts'):
            self.values()
        self.strict[0] ^= np.uint16(1 << 4)
        self.f[ext.MINIMA[0]][1, 0] = 2
        with self.assertRaisesRegex(ValueError, 'single-deletion flag drop_both'):
            self.values()

    def test_reconstructs_inclusive_cuts_in_line_state_order(self):
        full, fp, both, upper = (ext.panel.PANEL.index(name)
                                 for name in (ext.FULL, *ext.DROP, 'full_U'))
        cuts = np.array([[0, full, 1, 2], [0, fp, 1, 2], [0, both, 2, 2],
                         [ext.t.COUNT, full, 0, 0], [ext.t.COUNT, upper, 0, 0]])
        points, bits = ext.from_cuts(cuts, 4)
        np.testing.assert_array_equal(points, [1, 2, ext.t.COUNT * 4])
        np.testing.assert_array_equal(bits, [1, 3, 4])
        with self.assertRaisesRegex(ValueError, 'strict panel subset'):
            ext.from_cuts(np.row_stack((cuts, [ext.t.COUNT, fp, 1, 1])), 4)
        points, bits = ext.from_cuts(np.empty((0, 4), np.int32), 4)
        self.assertEqual((points.size, bits.size), (0, 0))

    def test_partial_read_and_hash_rejection(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
            dest = Path(tmp)
            key = ext.KEYS[0]
            path = dest / (key + '.npz')
            np.savez_compressed(path, **{name: np.array([i]) for i, name in enumerate(ext.FIELDS)})
            receipt = {'grid': {key: dict(bytes=path.stat().st_size, sha256=ext.t.hashfile(path))}}
            got = ext.read_at(dest, key, receipt, ('state',))
            self.assertEqual(list(got), ['state'])
            np.testing.assert_array_equal(got['state'], [1])
            with path.open('r+b') as archive:
                archive.seek(10)
                byte = archive.read(1)
                archive.seek(10)
                archive.write(bytes([byte[0] ^ 1]))
            with self.assertRaisesRegex(ValueError, 'extracted cell'):
                ext.read_at(dest, key, receipt, ('state',))


if __name__ == '__main__':
    unittest.main()
