"""Unit tests for the P39 lattice, risk calculation and P37 slice proof."""
import pickle
import unittest
from unittest.mock import patch

import numpy as np

import tm_data as t
import tm_run as scan
from tm_test import Witness, slice_level


class MixtureScanTest(unittest.TestCase):
    def test_registered_grid_and_scan_isolation(self):
        jobs = scan.tasks()
        self.assertEqual(len(jobs), 3465)
        self.assertEqual(jobs[0], ('TM0001', 0, 15))
        self.assertEqual(jobs[-1], ('TM3465', 0, 15))
        self.assertEqual(t.DESIGN['TM0001'], (0, 0, -4.))
        self.assertEqual(t.DESIGN['TM0301'], (0, 20, -4.))
        self.assertEqual(t.DESIGN['TM3465'], (20, 0, 1.))
        self.assertEqual(len(t.VERTICES) * t.WIDTH, 675)
        self.assertEqual(len(t.LINES), 8)
        self.assertEqual(len(t.REF), 24)
        self.assertEqual(set(scan.order()), set(range(len(jobs))))
        self.assertEqual(len(scan.order()), len(jobs))
        self.assertEqual(t.prior_scan.tasks()[0], (t.sr.RISK[0], 0, t.sr.WIDTH))
        self.assertIs(pickle.loads(pickle.dumps(scan.task)), scan.task)
        self.assertEqual(scan.name(*jobs[0]), 'TM0001')
        with self.assertRaises(ValueError):
            scan.name('TM0001', 0, 14)

    def test_vertices_reuse_exact_fp64_arrays(self):
        peaks = tuple(np.asarray([k * .1, -k * .1, -0.]) for k in range(1, 4))
        for coordinates, k in t.VERTEX_K.items():
            self.assertIs(t.mix(peaks, *coordinates), peaks[k - 1])
        self.assertFalse(t.same_bits(peaks[0], np.asarray([.1, -.1, 0.])))
        self.assertTrue(t.same_bits(peaks[0], peaks[0].copy()))

    def test_weight_and_gain_precede_product_normalization(self):
        rng = np.random.default_rng(39)
        normal = rng.normal(size=(14, 4, 576)).astype(np.float32)
        query = rng.normal(size=(5, 4, 576)).astype(np.float32)
        stacked = np.concatenate((normal, query)).astype(np.float64)
        center = np.median(stacked[:len(normal)], axis=(0, 2), keepdims=True)
        mad = np.median(np.abs(stacked[:len(normal)] - center), axis=(0, 2), keepdims=True)
        field = ((stacked - center) / np.maximum(1.e-8, mad))[:, (0, 1, 2, 3)].mean(axis=1)
        strongest = np.sort(field, axis=1)
        a, b, c = [strongest[:, -k:].mean(axis=1) for k in (1, 2, 3)]
        background = field.mean(axis=1)
        mixed = (5 * a + 10 * b + 5 * c) / 20
        formula = ((a, -.125), (b, -.5), (c, .25), (mixed, -.5), (mixed, .25))
        settings = ((20, 0, -.125), (0, 0, -.5), (0, 20, .25), (5, 5, -.5), (5, 5, .25))
        result = t.extend(query, normal, tuple(t.SETTINGS.index(item) for item in settings))
        for row, (peak, gain) in zip(result, formula, strict=True):
            raw = peak - gain * background
            loc = np.median(raw[:len(normal)])
            disp = max(1.e-8, np.median(np.abs(raw[:len(normal)] - loc)))
            expected = (raw[len(normal):] - loc) / disp / 1.4826
            self.assertTrue(t.same_bits(row, expected))

    def test_vertex_checks_all_fields_and_rebases_only_coordinates(self):
        key = 'TM0001'
        u = .435696935861624
        old_i = t.sr.LEVELS.index(u)
        new_i = t.LEVELS.index(u)
        shared = np.asarray([-2., 0., np.inf])
        stride = len(t.LINES) * len(shared)
        start = old_i * stride
        old = dict(u=np.asarray([old_i - 1, old_i, old_i, old_i + 1], np.uint16),
                   line=np.asarray([0, 0, 3, 0], np.uint8),
                   state=np.asarray([0, 0, 2, 0], np.uint16),
                   change=np.asarray([start - 3, start, start + 11, start + stride], np.uint32),
                   conditions=np.asarray([0, 128, 384, 0], np.uint16),
                   decisions=np.asarray([1, 3, 7, 1], np.uint64),
                   counts=np.zeros((t.sr.WIDTH, len(t.LINES), len(t.FIELDS)), np.uint16),
                   drop_fp=np.asarray([False, False, True, False]),
                   drop_both=np.asarray([False, False, False, False]),
                   VisA_rank=np.repeat(np.asarray([[.5], [-0.], [1.], [.4]]), 6, axis=1),
                   MVTec_minimum=np.arange(12, dtype=np.float64).reshape(4, 3),
                   KSDD2_counts=np.arange(28, dtype=np.int16).reshape(4, 7))
        old['counts'][old_i, 0, 3] = 9
        prior = (None, None, {t.VERTICES[key]: shared, t.CP: np.asarray(t.sr.LEVELS)})
        sliced = slice_level(old, len(shared), old_i)
        np.testing.assert_array_equal(sliced['change'], [0, 11])
        np.testing.assert_array_equal(sliced['line'], [0, 3])
        np.testing.assert_array_equal(sliced['counts'], old['counts'][old_i:old_i + 1])
        np.testing.assert_array_equal(sliced['MVTec_minimum'], old['MVTec_minimum'][1:3])
        sliced['u'] = np.full_like(sliced['u'], new_i)
        with patch.object(t.prior_scan, 'read', return_value=old) as read:
            witness = Witness(prior)
            witness(key, new_i, u, shared, sliced)
            self.assertEqual(witness.matches, 1)
            for field in ('decisions', 'conditions', 'counts', 'VisA_rank', 'MVTec_minimum'):
                with self.subTest(field=field):
                    changed = dict(sliced)
                    changed[field] = sliced[field].copy()
                    changed[field].flat[0] += 1
                    with self.assertRaisesRegex(ValueError, f'P37 vertex slice.*{field}'):
                        witness(key, new_i, u, shared, changed)
            self.assertEqual(witness.matches, 1)
            read.assert_called_once_with(prior, (t.VERTICES[key], 0, t.sr.WIDTH))


if __name__ == '__main__':
    unittest.main()
