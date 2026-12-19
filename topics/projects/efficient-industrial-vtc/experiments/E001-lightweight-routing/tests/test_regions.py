import unittest

import numpy as np

from ivt.regions import intersections


class Coverage(unittest.TestCase):
    def test_native_edges_and_noninteger_overlap(self):
        for h, w, nr, nc in [(24, 24, 24, 24), (100, 217, 24, 24), (31, 79, 13, 19),
                              (512, 672, 24, 24)]:
            mask = np.random.default_rng(33).random((h, w)) > .93
            def weights(n, bins):
                left = np.arange(bins)[:, None] * n
                edge = np.arange(n)[None, :] * bins
                return np.maximum(0, np.minimum(left+n, edge+bins) - np.maximum(left, edge))
            exact = weights(h, nr) @ mask.astype(int) @ weights(w, nc).T
            self.assertTrue(np.array_equal(intersections(mask, nr, nc), exact.ravel()))
        mask = np.zeros((48,48), dtype=bool)
        mask[1,1] = True
        self.assertEqual(np.flatnonzero(intersections(mask)).tolist(), [0])
        mask = np.zeros((49,49), dtype=bool)
        mask[2,2] = True
        self.assertEqual(np.flatnonzero(intersections(mask)).tolist(), [0, 1, 24, 25])
