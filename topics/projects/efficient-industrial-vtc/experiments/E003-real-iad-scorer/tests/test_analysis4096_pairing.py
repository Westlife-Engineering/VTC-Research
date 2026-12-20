"""Check pairing and original mask area on synthetic design records."""
import unittest

import numpy as np
import torch

from analysis4096.pairing import draw_scope, paired_rows, retention_rows
from analysis4096.sources import join_catalog
from s0.fit4096 import Split
from s0.records import canonical


class PairingTests(unittest.TestCase):
    def test_equal_class_weight_and_two_way_transitions(self):
        scope = draw_scope("visible", ("a", "b", "b", "b", "empty"), ("0", "1", "2", "3", "4"),
                           np.array([True, True, True, True, False]))
        total = np.array([1, 2, 2, 2, 0])
        left = np.array([1, 2, 0, 2, 0])
        right = np.array([0, 1, 2, 0, 0])
        macro, a, b, empty = paired_rows(scope, left, right, total)
        self.assertEqual(macro["object_n"], 4)
        self.assertEqual(macro["effective_categories"], 2)
        self.assertEqual(macro["visible_n"], 4)
        self.assertAlmostEqual(macro["hit_delta"], .5)
        self.assertAlmostEqual(macro["recall_delta"], (1 + 1 / 6) / 2)
        self.assertEqual((macro["hit_gain_n"], macro["hit_loss_n"], macro["both_hit_n"], macro["both_miss_n"]),
                         (2, 1, 1, 0))
        self.assertEqual((macro["recall_gain_n"], macro["recall_loss_n"], macro["recall_tie_n"]), (3, 1, 0))
        self.assertLess(macro["recall_ci_low"], macro["recall_ci_high"])
        self.assertEqual((a["recall_ci_low"], a["recall_ci_high"]), (1., 1.))
        self.assertEqual((b["visible_n"], empty["visible_n"], empty["recall_delta"]), (3, 0, None))
        self.assertEqual(paired_rows(scope, left, right, total), paired_rows(scope, left, right, total))
        retention = retention_rows(scope, left, total)
        self.assertAlmostEqual(retention[0]["hit_rate"], (1 + 2/3) / 2)
        self.assertEqual(retention[0]["positive_cells"], 7)
        self.assertIsNone(retention[-1]["hit_rate"])

    def test_resampled_views_move_with_the_physical_object(self):
        scope = draw_scope("visible", ("cat",) * 3, ("one", "one", "two"), np.ones(3, dtype=bool))
        weights = scope.strata[0].object_weights
        np.testing.assert_array_equal(weights[:, 0], weights[:, 1])
        np.testing.assert_array_equal(weights[:, 0] + weights[:, 2], np.full(2_000, 2))
        row, _ = paired_rows(scope, np.array([1, 1, 0]), np.array([0, 0, 1]), np.ones(3, dtype=int))
        self.assertAlmostEqual(row["recall_delta"], 1 / 3)
        self.assertEqual((row["recall_ci_low"], row["recall_ci_high"]), (-1., 1.))

    def test_empty_slice_has_missing_estimates_and_zero_counts(self):
        scope = draw_scope("tiny_visible", ("cat",), ("one",), np.zeros(1, dtype=bool))
        macro, category = paired_rows(scope, np.array([1]), np.array([0]), np.array([1]))
        for row in (macro, category):
            self.assertEqual(row["visible_n"], 0)
            self.assertEqual(row["object_n"], 0)
            self.assertIsNone(row["recall_ci_high"])
            self.assertEqual(row["hit_gain_n"], 0)


class CatalogTests(unittest.TestCase):
    def test_native_area_threshold_and_join_uses_frozen_order(self):
        split = Split(
            ("a.jpg", "b.jpg", "c.jpg"), ("part",) * 3, ("visible", "normal", "visible"),
            torch.empty(0), torch.empty(0), {},
        )
        objects = ("object_a", "object_b", "object_c")
        groups = ("cache_a.jpg", "cache_b.jpg", "cache_c.jpg")
        rows = [
            dict(view_id=view, role="design", category="part", visibility=state, object_id=obj,
                 group_id=obj, mask_pixels=pixels)
            for view, state, obj, pixels in zip(split.ids, split.visibility, objects, (2621, None, 2622), strict=True)
        ]
        cohort = join_catalog(split, objects, groups, b"".join(map(canonical, reversed(rows))))
        np.testing.assert_array_equal(cohort.tiny, [True, False, False])
        self.assertEqual(cohort.objects, objects)
        rows[0]["role"] = "calibration"
        with self.assertRaisesRegex(ValueError, "catalog disagrees"):
            join_catalog(split, objects, groups, b"".join(map(canonical, rows)))
        rows[0]["role"] = "design"
        rows[1]["group_id"] = rows[0]["group_id"]
        with self.assertRaisesRegex(ValueError, "repeats"):
            join_catalog(split, objects, groups, b"".join(map(canonical, rows)))


if __name__ == "__main__":
    unittest.main()
