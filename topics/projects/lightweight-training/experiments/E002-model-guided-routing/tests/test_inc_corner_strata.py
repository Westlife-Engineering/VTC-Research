"""Synthetic checks for A8 coverage, ranking, transitions and refitted gates."""
import unittest

import numpy as np

from e002.inc_corner_strata import (
    combine, decisions, effects, ranking, strata, transition_matrix, wins,
)
from e002.inc_score import folds


class CornerStrataTests(unittest.TestCase):
    def test_nested_extremes_and_edges(self):
        x = np.array([0, .3, .5, .9, 1, 1+2e-16, 0])
        y = np.array([0, .4, .2, .91, 1, 1-2e-16, 1])
        result = strata(x, y)
        expected = {"both90": [3, 4, 5], "both100": [4, 5], "exact1": [4],
                    "both_low": [0, 1], "both_zero": [0], "rest": [2, 6]}
        for label, ids in expected.items():
            np.testing.assert_array_equal(np.flatnonzero(result[label]), ids)
        for bad in (np.nan, -1, 1.01):
            with self.assertRaises(ValueError):
                strata([bad], [0])

    def test_all_normals_and_camera_weights(self):
        g = np.array([0, 0, 0, 1, 1])
        cam = np.array([0, 0, 1, 0, 0])
        v, n = np.array([1, 4, 0, 3, 2]), np.array([1, 3, 5, 2, 2])
        mask = np.array([1, 0, 1, 1, 0], dtype=bool)
        w = np.array([[1, 1], [2, 0], [0, 2]])
        result = ranking(mask, *wins(v, n, g, cam), g, cam, w)
        np.testing.assert_allclose(result["camera_auc"][0], [.5625, .125, 1])
        np.testing.assert_allclose(result["camera_win"][0], [1.25/3, .125, 1])
        np.testing.assert_allclose(result["within_auc"][0], [(1+1/12)/2, 1/12, 1])
        for i, row in enumerate(w):
            repeated = np.repeat(np.arange(len(g)), row[g])
            pos, neg = v[repeated[mask[repeated]]], n[repeated]
            diff = np.subtract.outer(pos, neg)
            self.assertAlmostEqual(result["auc"][0][i], ((diff > 0)+.5*(diff == 0)).mean())
        missing = ranking(mask & (g == 1), *wins(v, n, g, cam), g, cam, w)
        for sample, groups in missing.values():
            self.assertTrue(np.isnan(sample[1]) and np.isnan(groups[0]))

    def test_thresholds_replicate_products_and_use_strict_gates(self):
        g = np.tile(np.repeat(np.arange(3), 6), 2)
        batch = np.repeat([0, 1], 18)
        n = np.tile(np.arange(18), 2)+batch*100
        v = np.tile([16, 17, 18], 12)+batch*100
        w = np.array([[1, 1, 1], [2, 0, 1], [1, 2, 0]])
        masks = {"all": g >= 0, "sub": g != 2}
        point, _, rates = decisions(v, n, g, batch, masks, w)
        self.assertEqual(point["hit10"][0], 0)
        self.assertEqual(point["t10"][0], 16)
        self.assertNotIn(("sub", "batch_fp10"), rates)
        for target in (10, 5):
            for i, row in enumerate(w):
                hits, fps, selected = [], [], []
                for b in (0, 1):
                    idx = np.flatnonzero(batch == b)
                    repeated = np.repeat(idx, row[g[idx]])
                    h, f, _ = folds(v[repeated], n[repeated], g[repeated], target/100)
                    hits.extend(h)
                    fps.extend(f)
                    selected.extend(h[masks["sub"][repeated]])
                for label, key, values in (("all", "hit", hits), ("all", "fp", fps), ("sub", "hit", selected)):
                    self.assertAlmostEqual(rates[label, "batch_"+key+str(target)][0][i], np.mean(values))

    def test_same_case_reversals(self):
        scores = np.array([[1, 0, 1], [0, 0, 0], [0, 1, 0],
                           [0, 1, 1], [0, 0, 0], [1, 0, 1]])
        matrix = transition_matrix(scores, 0, 2)
        np.testing.assert_array_equal(matrix, [[0, 1, 1], [0, 0, 0], [1, 0, 0]])
        coef = dict(effects())
        np.testing.assert_array_equal(coef["QR_12_72"]+coef["QR_72_576"], coef["QR_12_576"])
        np.testing.assert_array_equal(combine(coef["QR_12_576"], scores), [2, -2, 1])


if __name__ == "__main__":
    unittest.main()
