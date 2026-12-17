"""Spatial and ranking regression tests for the two expert patch grids."""
import unittest

import numpy as np

from expert_maps import area_map, descending_order, mean_top_one_percent, overlap, selection_maps


class ExpertMapTests(unittest.TestCase):
    def test_area_weights_preserve_constants_and_field_mean(self):
        for size in (1, 24, 28, 31):
            self.assertTrue(np.all(overlap(size, 24).sum(axis=1) == size))
        const = np.full((28, 28), np.float32(0.375))
        np.testing.assert_array_equal(area_map(const), np.full((24, 24), 0.375))
        rectangular = np.arange(28 * 31).reshape(28, 31)
        self.assertAlmostEqual(area_map(rectangular).mean(), rectangular.mean())

    def test_corner_pulses_remain_in_the_same_corner(self):
        for (row, col), target in (((0, 0), (0, 0)), ((0, 27), (0, 23)),
                                   ((27, 0), (23, 0)), ((27, 27), (23, 23))):
            raw = np.zeros((28, 28))
            raw[row, col] = 1
            expected = np.zeros((24, 24))
            expected[target] = (24 / 28) ** 2
            np.testing.assert_allclose(area_map(raw), expected, atol=1e-15)

    def test_non_corner_overlaps_in_same_row_and_column(self):
        raw = np.zeros((28, 28))
        raw[5, 6] = 1
        expected = np.zeros((24, 24))
        expected[4, 5] = 20 * 24 / (28 * 28)
        expected[5, 5] = 4 * 24 / (28 * 28)
        np.testing.assert_allclose(area_map(raw), expected, atol=1e-15)
        np.testing.assert_array_equal(area_map(raw.T), area_map(raw).T)

    def test_dino_two_by_two_pool_and_tie_break(self):
        dino = np.zeros((48, 48), dtype=np.float32)
        dino[4, 45] = dino[5, 44] = 7.5
        dino[5, 46] = 7.5
        patchcore = np.zeros((28, 28, 5), dtype=np.float32)
        arrays = selection_maps(dino, patchcore)
        self.assertEqual(arrays["dino192_heatmap"][2, 22], 7.5)
        self.assertEqual(arrays["dino192_heatmap"][2, 23], 7.5)
        self.assertEqual(arrays["dino192_heatmap"].sum(), 15)
        np.testing.assert_array_equal(arrays["dino192_order"][:2], (2 * 24 + 22, 2 * 24 + 23))
        np.testing.assert_array_equal(arrays["pc_map_1_order"], np.arange(192))
        self.assertEqual(len(set(arrays["dino192_order"])), 192)

    def test_patchcore_uses_each_requested_neighbor_count(self):
        dino = np.zeros((48, 48), dtype=np.float32)
        patchcore = np.zeros((28, 28, 5), dtype=np.float32)
        patchcore[0, 27] = (1, 1, 1, 1, 1)
        patchcore[27, 0] = (0, 1, 2, 3, 4)
        arrays = selection_maps(dino, patchcore)
        self.assertEqual(arrays["pc_map_1_order"][0], 23)
        self.assertEqual(arrays["pc_map_5_order"][0], 23 * 24)
        self.assertAlmostEqual(arrays["pc_map_5_heatmap"][23, 0], 2 * (24 / 28) ** 2)
        patchcore[0, 0] = (1, 0, 0, 0, 0)
        with self.assertRaisesRegex(ValueError, "out of order"):
            selection_maps(dino, patchcore)

    def test_image_readout_uses_exactly_23_dino_patches(self):
        dino = np.arange(48 * 48, dtype=np.float32).reshape(48, 48)
        self.assertEqual(mean_top_one_percent(dino), np.arange(2281, 2304).mean())
        self.assertEqual(mean_top_one_percent(np.array([[1, 9]])), 9)

    def test_all_equal_heatmap_keeps_smallest_indices(self):
        np.testing.assert_array_equal(descending_order(np.ones((24, 24))), np.arange(192))


if __name__ == "__main__":
    unittest.main()
