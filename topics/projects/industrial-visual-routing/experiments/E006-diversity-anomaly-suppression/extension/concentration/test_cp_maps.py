"""CPU controls for concentration features on synthetic maps."""

import math
import statistics
import unittest

import numpy as np

import cp_maps


class TestCpMaps(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(115)
        data = rng.integers(-7, 11, size=(17, 4, 576)).astype(np.float64)
        data = data * np.array([0.5, 0.01, 2., 5.])[None, :, None]
        data[:12, 1] = 3.
        data[12:, 1] = 3. + data[12:, 1] * 1.e-7
        self.normal, self.query = data[:12], data[12:]

    def test_inventory(self):
        fields = ("raw", "merger", "three", "four")
        pairs = (
            (1, 3), (1, 12), (3, 12), (6, 24), (12, 48), (24, 96),
            (48, 192), (96, 384), (192, 576), (3, 576), (12, 576), (1, 576),
        )
        self.assertEqual(cp_maps.FIELDS, fields)
        self.assertEqual(cp_maps.PAIRS, pairs)
        self.assertEqual(cp_maps.DESIGN, tuple((field, *pair) for field in fields for pair in pairs))
        self.assertEqual(cp_maps.NAMES, tuple(f"CP{i:02d}" for i in range(1, 49)))

    def test_features_against_row_reference(self):
        centers = [statistics.median(self.normal[:, layer, :].flat) for layer in range(4)]
        scales = [
            max(1.e-8, statistics.median(abs(value - center) for value in self.normal[:, layer, :].flat))
            for layer, center in enumerate(centers)
        ]
        reference = []
        for row in (*self.normal, *self.query):
            cells = list(zip(*row.tolist()))
            standard = [
                [(value - center) / scale for value, center, scale in zip(cell, centers, scales)]
                for cell in cells
            ]
            fields = (
                [cell[0] for cell in cells],
                [cell[0] for cell in standard],
                [sum(cell[1:]) / 3 for cell in standard],
                [sum(cell) / 4 for cell in standard],
            )
            values = []
            for field in fields:
                ordered = sorted((max(value, 0.) for value in field), reverse=True)
                for k, m in cp_maps.PAIRS:
                    denominator = math.fsum(ordered[:m])
                    values.append(math.fsum(ordered[:k]) / denominator if denominator else 0.)
            reference.append(values)

        actual = cp_maps.features(self.query, self.normal)
        self.assertEqual(actual.shape, (17, 48))
        self.assertEqual(actual.dtype, np.dtype("float64"))
        self.assertTrue(np.isfinite(actual).all())
        self.assertTrue(((0. <= actual) & (actual <= 1.)).all())
        np.testing.assert_allclose(actual, reference, rtol=2.e-14, atol=2.e-15)

    def test_ties_and_zero_mass(self):
        normal = np.zeros((12, 4, 576))
        query = np.stack((
            np.full((4, 576), 2.),
            np.full((4, 576), -3.),
            np.repeat(np.array([1., -1., -1., -1.])[:, None], 576, axis=1),
        ))
        actual = cp_maps.features(query, normal)
        uniform = [k / m for k, m in cp_maps.PAIRS]
        np.testing.assert_array_equal(actual[:12], np.zeros((12, 48)))
        np.testing.assert_array_equal(actual[12], uniform * 4)
        np.testing.assert_array_equal(actual[13], np.zeros(48))
        np.testing.assert_array_equal(actual[14], uniform * 2 + [0.] * 24)

    def test_query_batch_does_not_affect_fitting(self):
        batch = self.query[[4, 0, 1]].copy()
        batch[1] = 1.e10
        expected_rows = [*range(12), 16, 13]
        for function in (cp_maps.features, cp_maps.tail_check):
            expected = function(self.query, self.normal)[expected_rows]
            actual = function(batch, self.normal)[[*range(12), 12, 14]]
            np.testing.assert_array_equal(actual, expected)

    def test_large_positive_mass(self):
        row = np.tile([1.e306, -1.e306], 288)
        normal = np.broadcast_to(row, (12, 4, 576))
        with np.errstate(over="raise", invalid="raise"):
            actual = cp_maps.features(normal[:1], normal)
        ratios = [min(k, 288) / min(m, 288) for k, m in cp_maps.PAIRS]
        np.testing.assert_array_equal(actual, np.tile(ratios * 4, (13, 1)))

    def test_tail_check_against_p9(self):
        from extension.map_shape import shape

        ids = ("MS0060", "MS0296", "MS0553")
        columns = [shape.PATHS.index(arm) for arm in ids]
        for query, normal in (
            (self.query, self.normal),
            (self.query.astype(np.float32), self.normal.astype(np.float32)),
            (np.ones_like(self.query), np.ones_like(self.normal)),
        ):
            with self.subTest(dtype=query.dtype, uniform=np.ptp(query) == 0.):
                expected = shape.signals(query, normal)[:, columns]
                np.testing.assert_array_equal(cp_maps.tail_check(query, normal), expected)


if __name__ == "__main__":
    unittest.main()
