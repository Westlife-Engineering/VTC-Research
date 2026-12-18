"""Unit checks for P52 set geometry, receipt corruption, and reader identity."""
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import cc_features as c


def visual_order(lo, hi):
    ids = np.arange(c.CELLS, dtype=np.int16)
    return ids[(ids % c.SIDE >= lo) & (ids % c.SIDE < hi)]


class FeatureTests(unittest.TestCase):
    def test_identical_set_and_order(self):
        idx = visual_order(0, 8)
        np.testing.assert_array_equal(c.spatial_values(idx, idx, idx, idx),
                                      np.zeros(len(c.FEATURE_NAMES)))

    def test_prefix_counts_use_the_pick_order(self):
        idx = visual_order(0, 8)
        features = c.spatial_values(idx, idx, idx, idx[::-1])
        np.testing.assert_array_equal(features[:6], [24, 48, 96, 48, 0, 192])
        np.testing.assert_array_equal(features[6:], 0.)

    def test_exclusive_distance_uses_raster_coordinates(self):
        fr, fo = visual_order(0, 8), visual_order(16, 24)
        features = c.spatial_values(fr, fo, fr, fo)
        np.testing.assert_array_equal(features[:6], [24, 48, 96, 144, 192, 192])
        np.testing.assert_allclose(features[6:11], 0., atol=1.e-15)
        self.assertAlmostEqual(features[-1], 12.5 / c.DIAGONAL)

    def test_density_and_dispersion_direction(self):
        fr = visual_order(0, 8)
        fo = np.flatnonzero(c.X % 3 == c.Y % 3).astype(np.int16)
        values = dict(zip(c.FEATURE_NAMES, c.spatial_values(fr, fo, fr, fo), strict=True))
        mirrored = c.spatial_values(fo, fr, fo, fr)
        self.assertGreater(values['delta_nn_mean'], 0.)
        self.assertLess(values['delta_density_r2'], 0.)
        self.assertGreater(values['delta_grid_occupancy'], 0.)
        self.assertLess(values['delta_cover_mean'], 0.)
        self.assertLess(values['delta_cover_p95'], 0.)
        np.testing.assert_array_equal(mirrored[6:11], -np.asarray(list(values.values())[6:11]))
        self.assertEqual(mirrored[-1], values['exchange_distance'])

    def test_entry_hash_and_budget(self):
        idx = visual_order(0, 8)
        full = c.positions(15, 22)
        keep = np.r_[np.arange(15), idx + 15, np.arange(591, 613)]
        entry = dict(selected=idx.tolist(), selection_order=idx[::-1].tolist(),
                     position_hash=c.sha(full[:, keep].tobytes()), layer_lengths=[229] * 28,
                     kv_shape=[1, 4, 229, 128], kv_bytes=13131776)
        # No scores or generated fields are required to authenticate the geometry.
        selected, order = c.entry_indices(entry, full, 15)
        np.testing.assert_array_equal(selected, idx)
        np.testing.assert_array_equal(order, idx[::-1])
        for name, wrong in (
            ('selected', [0] * 192), ('selection_order', [True] + entry['selection_order'][1:]),
            ('position_hash', '0' * 64), ('kv_shape', [1, 4, 613, 128]),
        ):
            with self.subTest(name=name), self.assertRaises(ValueError):
                c.entry_indices({**entry, name: wrong}, full, 15)

    def test_signed_json_rejects_changed_bytes(self):
        with TemporaryDirectory(prefix='p52-feature-test-', dir=c.R / 'tmp') as tmp:
            path = Path(tmp) / 'accepted.json'
            path.write_bytes(b'{"count":876}')
            expected = c.sha(path.read_bytes())
            evidence = {}
            self.assertEqual(c.read_signed(path, expected, evidence), {'count': 876})
            self.assertEqual(evidence, {str(path.relative_to(c.R)): expected})
            path.write_bytes(b'{"count":875}')
            with self.assertRaises(ValueError):
                c.read_signed(path, expected, evidence)

    def test_publication_and_downstream_order(self):
        arrays = dict(feature_names=np.asarray(c.FEATURE_NAMES),
                      phase=np.array(['cal', 'test', 'cal']), dataset=np.array(['VisA'] * 3),
                      ids=np.array(['A', 'C', 'B']), groups=np.array(['G1', 'G3', 'G2']),
                      values=np.zeros((3, len(c.FEATURE_NAMES))))
        stream = io.BytesIO()
        np.savez_compressed(stream, **arrays)
        payload = stream.getvalue()
        receipt = json.dumps(dict(npz_sha256=c.sha(payload),
                                  script_sha256=c.sha(Path(c.__file__).read_bytes()))).encode()
        with TemporaryDirectory(prefix='p52-feature-test-', dir=c.R / 'tmp') as tmp:
            out = Path(tmp) / 'features'
            with patch.object(c, 'OUT', out):
                c.publish_features((payload, receipt))
                c.publish_features((payload, receipt), verify=True)
                with self.assertRaises(ValueError):
                    c.publish_features((payload, b'{}'))
                loaded = c.load_features(out)
            with patch.dict(c.COUNTS, {('cal', 'VisA'): 2}):
                expected = [{'id': 'A', 'group_id': 'G1'}, {'id': 'B', 'group_id': 'G2'}]
                part = c.subset(loaded, 'cal', 'VisA', expected)
                self.assertEqual(part['ids'].tolist(), ['A', 'B'])
                with self.assertRaises(ValueError):
                    c.subset(loaded, 'cal', 'VisA', expected[::-1])
                with self.assertRaises(ValueError):
                    c.subset(loaded, 'cal', 'VisA', [expected[0], {'id': 'B', 'group_id': 'G3'}])


if __name__ == '__main__':
    unittest.main()
