"""Check validation BCE reconstruction and paired object resampling."""
from __future__ import annotations

import unittest

import numpy as np
import torch

from s0.head import mask_loss
from val_sensitivity import (
    DRAWS, OBSERVED_EPOCHS, bootstrap_curves, bootstrap_scopes, contrast_rows, image_bce,
    minimum_rows, smoothing_rows,
)


class ValidationSensitivityTests(unittest.TestCase):
    def test_binary_weighted_bce_matches_original_with_extreme_logits(self):
        logits = np.array([[-1000, 1000, 0], [1000, -1000, 1]], dtype=np.float32)
        coverage = np.array([[0, 0.02, 0], [0, 0.2, 0.001]], dtype=np.float32)
        values = image_bce(logits, coverage > 0, 20.0)
        np.testing.assert_allclose(values, [np.log(2) / 3, (21_000 + 20 * np.logaddexp(0, -1)) / 3])
        recorded = mask_loss(torch.from_numpy(logits), torch.from_numpy(coverage), 20.0)
        self.assertAlmostEqual(float(recorded) / values.mean(), 1, places=6)
        with self.assertRaisesRegex(ValueError, "hard targets"):
            image_bce(logits, coverage, 20.0)

    def test_object_resampling_keeps_views_together_and_fixed_shares(self):
        categories = ("a", "a", "a", "a", "b", "b")
        objects = ("x", "x", "y", "z", "u", "v")
        states = ("normal", "normal", "normal", "visible", "normal", "visible")
        scopes = bootstrap_scopes(categories, objects, states)
        repeated = scopes["normal"].strata[0].object_weights
        np.testing.assert_array_equal(repeated[:, 0], repeated[:, 1])
        observed_values = np.array([2, 2, 6, 20, 10, 40], dtype=float)
        curves = bootstrap_curves(np.column_stack((observed_values, observed_values + 2)), scopes)
        observed, sampled = curves["combined"]
        np.testing.assert_allclose(observed, [observed_values.mean(), observed_values.mean() + 2])
        np.testing.assert_allclose(sampled[:, 1] - sampled[:, 0], 2)
        self.assertTrue(np.ptp(sampled[:, 0]) > 0)
        np.testing.assert_allclose(curves["visible"][1][:, 0], 30)
        with self.assertRaisesRegex(ValueError, "physical objects"):
            bootstrap_scopes(categories, ("x", "x", "y", "x", "u", "v"), states)

    def test_smoothing_limits_windows_to_dense_epochs(self):
        epochs = OBSERVED_EPOCHS
        values = np.array([100.0] * 20 + [0.0] * (len(epochs) - 20))
        values[1:7] = [8, 9, 1, 9, 8, 8]
        minima = {(row["width"], row["statistic"]): row for row in smoothing_rows(epochs, values)}
        self.assertEqual(len(minima), 6)
        self.assertEqual(minima[3, "mean"]["center_epoch"], 3)
        self.assertEqual(minima[3, "median"]["center_epoch"], 3)
        self.assertTrue(all(1 <= row["start_epoch"] <= row["end_epoch"] <= 20 for row in minima.values()))

    def test_windows_and_minimum_frequencies_use_specified_observations(self):
        epochs = OBSERVED_EPOCHS
        observed = np.array(epochs, dtype=float)
        sampled = np.tile(observed, (DRAWS, 1))
        pairs = list(contrast_rows(observed, sampled, epochs, 4, 7))
        self.assertEqual(len(pairs), 16)
        comparison, = [row for row in pairs if row["comparison"] == "old-recall-best"]
        self.assertEqual((comparison["delta"], comparison["p025"], comparison["p975"]), (3, 3, 3))
        late, = [row for row in pairs if row["comparator"] == "100-140-checkpoints" and row["reference"] == "16-20"]
        self.assertEqual(late["comparator_epochs"], "100 110 120 130 140")
        self.assertEqual(late["delta"], 102)
        modified = sampled[:3].copy()
        modified[1, :2] = -1
        modified[-1, -1] = -1
        minima = list(minimum_rows(observed, modified, epochs))
        all_observed = {row["epoch"]: row["draw_count"] for row in minima if row["candidate_set"] == "all-observed"}
        dense = {row["epoch"]: row["draw_count"] for row in minima if row["candidate_set"] == "epochs-1-20"}
        self.assertEqual((all_observed[1], all_observed[2], all_observed[140]), (2, 0, 1))
        self.assertEqual(dense[1], 3)
        self.assertEqual(sum(all_observed.values()), 3)


if __name__ == "__main__":
    unittest.main()
