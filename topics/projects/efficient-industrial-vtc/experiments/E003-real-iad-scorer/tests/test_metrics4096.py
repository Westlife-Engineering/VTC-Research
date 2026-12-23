import json
import unittest

import torch

from s0.metrics4096 import _cell_metrics, _uniform_counts, baselines, evaluate, per_view_counts


def _empty_rows(n):
    return torch.zeros(1, dtype=torch.bfloat16).expand(n, 576, 3584)


class DesignMetricsTests(unittest.TestCase):
    def test_metrics_group_exact_ties_across_views(self):
        scores = torch.tensor([[3., 2., 2., 1., 0.]])
        positive = torch.tensor([[True, True, False, True, False]])
        result = _cell_metrics(scores, positive)
        self.assertAlmostEqual(result["average_precision"], 29 / 36)
        self.assertEqual(result["auroc"], .75)
        # Swapping equally scored rows changes a stable ranking but not tied thresholds.
        swapped = positive[:, [0, 2, 1, 3, 4]]
        self.assertEqual(_cell_metrics(scores.reshape(5, 1), swapped.reshape(5, 1)), result)
        all_equal = _cell_metrics(torch.zeros_like(scores), positive)
        self.assertEqual(all_equal["average_precision"], .6)
        self.assertEqual(all_equal["auroc"], .5)

    def test_visible_images_are_averaged_within_class_before_macro(self):
        coverage = torch.zeros(6, 576)
        coverage[0, [0, 72, 191, 192]] = .01
        coverage[1, 250] = 1
        coverage[2, [0, 1]] = .5
        categories = ("a", "a", "b", "a", "c", "b")
        visibility = ("visible", "visible", "visible", "normal", "normal", "invisible")
        logits = torch.zeros_like(coverage)
        logits[3, 576 - 1] = 5
        logits[4, 576 - 1] = 6
        logits[5, 576 - 1] = 10

        report = evaluate(logits, _empty_rows(6), coverage, categories, visibility)
        k72 = report["retention"]["72"]
        k192 = report["retention"]["192"]
        self.assertEqual(k72["by_category"]["a"], {"visible_n": 2, "hit_rate": .5, "defect_cell_recall": .125})
        self.assertEqual(k192["by_category"]["a"]["defect_cell_recall"], .375)
        self.assertEqual(k72["by_category"]["c"], {"visible_n": 0, "hit_rate": None, "defect_cell_recall": None})
        self.assertEqual(k72["effective_categories"], 2)
        self.assertEqual(k72["visible_n"], 3)
        self.assertEqual(k72["macro_hit_rate"], .75)
        self.assertEqual(k72["macro_defect_cell_recall"], 9 / 16)
        self.assertEqual(k192["macro_defect_cell_recall"], 11 / 16)
        self.assertEqual(report["selection_score"], .625)
        self.assertEqual(report["cell"]["positive_cells"], 7)
        self.assertEqual(report["normal_max"]["n"], 2)
        self.assertEqual(report["normal_max"]["p50"], 5.5)
        self.assertEqual(report["invisible_max"]["max"], 10)
        json.dumps(report, allow_nan=False)

        paired = per_view_counts(logits, coverage, categories, visibility)
        self.assertEqual(paired[0], {"category": "a", "visibility": "visible", "defect_cells": 4,
                                     "retained_defect_cells": {"72": 1, "192": 3}})
        self.assertEqual(paired[4]["retained_defect_cells"], {"72": 0, "192": 0})

    def test_missing_label_and_normal_denominators(self):
        limit = torch.finfo(torch.float32).max
        logits = torch.stack((torch.full((576,), -limit), torch.full((576,), limit)))
        empty = torch.zeros_like(logits)
        report = evaluate(logits, _empty_rows(2), empty, ("a", "a"), ("normal", "normal"))
        self.assertIsNone(report["cell"]["average_precision"])
        self.assertIsNone(report["cell"]["auroc"])
        self.assertIsNone(report["selection_score"])
        self.assertIsNone(report["retention"]["72"]["macro_hit_rate"])
        self.assertEqual(report["normal_max"]["p50"], 0)
        self.assertEqual(report["invisible_max"]["n"], 0)
        self.assertIsNone(report["invisible_max"]["p95"])
        json.dumps(report, allow_nan=False)

        all_positive = evaluate(logits, _empty_rows(2), torch.ones_like(logits), ("a", "a"), ("visible", "visible"))
        self.assertEqual(all_positive["cell"]["average_precision"], 1.)
        self.assertIsNone(all_positive["cell"]["auroc"])
        self.assertEqual(all_positive["normal_max"]["n"], 0)
        self.assertEqual(all_positive["selection_score"], 11 / 48)

    def test_inconsistent_visibility_and_nonfinite_scores_rejected(self):
        logits = torch.zeros(1, 576)
        with self.assertRaisesRegex(ValueError, "contradicts"):
            evaluate(logits, _empty_rows(1), logits, ("a",), ("visible",))
        with self.assertRaisesRegex(ValueError, "contradicts"):
            evaluate(logits, _empty_rows(1), torch.ones_like(logits), ("a",), ("invisible",))
        with self.assertRaisesRegex(ValueError, "reviewed"):
            evaluate(logits, _empty_rows(1), logits, ("a",), ("excluded",))
        with self.assertRaisesRegex(ValueError, "finite coverage"):
            evaluate(logits, _empty_rows(1), logits + 1.01, ("a",), ("normal",))
        with self.assertRaisesRegex(ValueError, "finite CPU FP32 scores"):
            evaluate(logits + torch.inf, _empty_rows(1), logits, ("a",), ("normal",))


class BaselineTests(unittest.TestCase):
    def test_uniform_uses_all_columns_on_the_e001_rows(self):
        selections = _uniform_counts(torch.eye(576, dtype=torch.bool))
        expected_rows = {72: (4, 12, 20), 192: (1, 4, 7, 10, 13, 16, 19, 22)}
        for k, counts in selections.items():
            selected = [i for i, hit in enumerate(counts) if hit]
            self.assertEqual(selected, [r * 24 + c for r in expected_rows[k] for c in range(24)])

    def test_norm_scores_in_fp32_and_breaks_exact_ties_in_original_order(self):
        rows = torch.zeros(2, 576, 3584, dtype=torch.bfloat16)
        rows[0, :71, 0] = 2
        rows[0, 71, 0] = rows[0, 575, 0] = 1
        rows[0, 575, 1] = .0625
        coverage = torch.zeros(2, 576)
        coverage[0, 575] = 1
        coverage[1, [71, 72, 191, 192]] = 1
        report = baselines(rows, coverage, ("a", "b"), ("visible", "visible"))
        norm = report["token_norm"]["retention"]
        self.assertEqual(norm["72"]["by_category"]["a"]["defect_cell_recall"], 1.)
        self.assertEqual(norm["72"]["by_category"]["b"]["defect_cell_recall"], .25)
        self.assertEqual(norm["192"]["by_category"]["b"]["defect_cell_recall"], .75)
        self.assertEqual(set(report["uniform"]), {"retention"})
        self.assertIn("cell", report["token_norm"])
        json.dumps(report, allow_nan=False)

    def test_nonfinite_norm_is_rejected(self):
        rows = torch.full((1,), torch.nan, dtype=torch.bfloat16).expand(1, 576, 3584)
        with self.assertRaisesRegex(ValueError, "finite CPU FP32 scores"):
            baselines(rows, torch.zeros(1, 576), ("a",), ("normal",))


if __name__ == "__main__":
    unittest.main()
