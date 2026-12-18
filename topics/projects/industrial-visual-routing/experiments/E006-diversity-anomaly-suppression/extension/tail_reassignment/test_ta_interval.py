"""Synthetic checks for P28c score sources, tied cutoffs and exact image indices."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from ta_interval import (combine, cutpoints, product_cross, reading, route_masks,
                         run_values, transitions, write_array)


class IntervalTests(unittest.TestCase):
    def test_route_equality_and_trigger(self):
        h = np.array([[True, True, False, True], [True, True, False, True]])
        cp = np.tile([.4, .5, .8, .9], (2, 1))
        np.testing.assert_array_equal(route_masks(h, cp, np.array([.5, .5]), np.array([0, 1])),
                                      [[False, True, False, True], [True, False, False, False]])

    def test_run_values_keep_row_and_boundary(self):
        grid = np.arange(6, dtype=np.int32)
        start = np.array([0, 2, 6, 9])
        values = np.array([[7], [3], [4], [2]])
        for row, expected in enumerate(([7, 7, 3, 3, 3, 3], [4, 4, 4, 2, 2, 2])):
            np.testing.assert_array_equal(run_values(start, values, row, grid, 6).ravel(), expected)

    def test_empirical_95th_percentile_with_ties(self):
        cal = np.array([[0] * 17 + [1, 1, 3], [0] * 19 + [5]])
        cuts, counts = cutpoints(cal)
        np.testing.assert_array_equal(cuts, [1, 0])
        np.testing.assert_array_equal(counts, [[17, 2, 1], [0, 19, 1]])
        obs, alarm, ties = reading(np.array([[1, 1, 2], [1, 0, 0]]), cuts, np.array([0, 1, 2]))
        np.testing.assert_array_equal(obs[:, :3], [[0, 0, 1], [0, 1, 0]])
        np.testing.assert_array_equal(alarm, [[False, False, True], [True, False, False]])
        np.testing.assert_array_equal(ties, [[1, 1, 0], [0, 1, 1]])

    def test_all_16_score_sources_and_alarm_image_index(self):
        y = np.array([0, 1, 2, 0, 1, 2])
        g = np.array([[1, 0, 1, 0, 1, 0]])
        w = np.array([[0, 1, 0, 1, 0, 1]])
        c0 = np.array([[0., 0.]])
        c1 = np.array([[.5, .5]])
        values, alerts, ties, cuts, _ = product_cross(c0, c1, g, w, y)
        self.assertEqual(values.shape, (1, 16, 13))
        for scenario in range(16):
            active = np.array([bool(scenario & (1 << (int(k) + 1))) for k in y])
            x = np.where(active, w, g)
            threshold = np.array([.5 if scenario & 1 else 0.])
            raw, alarm, same = reading(x, threshold, y)
            np.testing.assert_array_equal(alerts[:, scenario], alarm)
            np.testing.assert_array_equal(values[:, scenario], raw)
            np.testing.assert_array_equal(ties[:, scenario], same)
        np.testing.assert_array_equal(cuts, [[0, .5]])
        movement, gain_ptr, gain, loss_ptr, loss = transitions(alerts, [np.arange(3), np.arange(3, 6)], y)
        np.testing.assert_array_equal(gain[gain_ptr[15]:gain_ptr[16]], [1, 3, 5])
        np.testing.assert_array_equal(loss[loss_ptr[15]:loss_ptr[16]], [0, 2, 4])
        np.testing.assert_array_equal(movement[0, 15, :, :, 2:],
                                      [[[0, 1], [1, 0], [0, 1]], [[1, 0], [0, 1], [1, 0]]])

    def test_library_uses_macro_ranks_and_pooled_micro(self):
        products = np.zeros((1, 16, 2, 13))
        products[0, 0, :, 7:10] = [[.5, .25, 1], [1, .5, 2]]
        result = combine(products, 5, factor=True)
        np.testing.assert_array_equal(result[0, 0, 7:10], [.75, .375, .6])

    def test_verify_checks_array_contents_and_dtype(self):
        with TemporaryDirectory(dir='/tmp') as directory:
            p = Path(directory) / 'a.npz'
            source = {'s': np.arange(2, dtype=np.int32)}
            expected = write_array(p, source, False, True)
            self.assertEqual(write_array(p, source, True, True), expected)
            with self.assertRaises(Exception):
                write_array(p, {'s': np.arange(2, dtype=np.int64)}, True, True)


if __name__ == '__main__':
    unittest.main()
