from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

import st_transfer as transfer


class TransferTests(unittest.TestCase):
    def test_canonical_endpoints_in_both_orders_and_at_constants(self):
        selector = np.array([False, True, False])
        forward = dict(low="A", high="B", mode="W")
        reverse = dict(low="B", high="A", mode="W")
        static = dict(low="B", high="B", mode="static")
        np.testing.assert_array_equal(transfer.assignment(selector, forward, "A", "B"), selector)
        np.testing.assert_array_equal(transfer.assignment(selector, reverse, "A", "B"), ~selector)
        np.testing.assert_array_equal(transfer.assignment(np.zeros_like(selector), static, "A", "B"),
                                      np.ones_like(selector))
        with self.assertRaisesRegex(ValueError, "route endpoints"):
            transfer.assignment(selector, forward, "A", "C")

    def test_mask_order_uses_sample_ids(self):
        original = [{"id": key} for key in ("b", "c", "a")]
        prepared = [{"id": key} for key in ("a", "b", "c")]
        np.testing.assert_array_equal(transfer.id_order(original, prepared), [2, 0, 1])
        with self.assertRaisesRegex(ValueError, "test ID join"):
            transfer.id_order(original, prepared[:2] + prepared[:1])

    def test_strict_recount_all_combinations_and_equal_changed_scores(self):
        labels = np.array([1, 0, 2, 0, 1, 2])
        scores = np.array([[.5, .5, .75, .875, .75, .5], [.75, .5, .5, .875, .75, .5]])
        cuts = np.array([[.5, .75, 1.], [.75, .5, 0.]])
        # The second image changed endpoints but received equal raw scores.
        changed = np.array([True, True, True, False, False, False])
        counts, eligible = transfer.recount(labels, scores, cuts, changed)
        np.testing.assert_array_equal(eligible, [[1, 1, 2], [1, 1, 2]])
        expected = np.empty_like(counts)
        for s, group in enumerate((~changed, changed)):
            for i, (answer, threshold) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
                alarms = scores[answer, :, None] > cuts[threshold, None, :]
                for m, label in enumerate((labels == 1, labels == 0, labels > 0)):
                    expected[s, i, m] = alarms[group & label].sum(axis=0)
        np.testing.assert_array_equal(counts, expected)
        self.assertEqual(counts[1, transfer.GW, 1, 2], 1)
        self.assertEqual(counts[1, transfer.WW, 1, 0], 0)

    def test_panel_rejects_wrong_signed_counts_and_handles_empty_subgroups(self):
        labels = np.array([0, 2])
        scores = np.array([[.75, .75], [.5, .5]])
        test = SimpleNamespace(products={"a": [0, 1]}, scores=scores, labels=labels)
        cuts = np.array([[[.5, .75], [.5, .5]]])
        changed = np.array([False, False])
        signed = np.array([[[[0, 0], [1, 0], [0, 0]], [[0, 0], [1, 1], [0, 0]]]])
        actual, n = transfer.panel(test, [0, 1], cuts, signed, changed)
        self.assertFalse(actual[:, 1].any())
        np.testing.assert_array_equal(n, [[[0, 1, 1], [0, 0, 0]]])
        signed[0, 1, 1, 1] = 0
        with self.assertRaisesRegex(ValueError, "matched alarms"):
            transfer.panel(test, [0, 1], cuts, signed, changed)

    def test_effects_and_paired_events_exclude_observed_from_draw_summaries(self):
        counts = np.array([
            [[1, 2, 2, 2], [2, 2, 2, 2], [2, 2, 2, 2]],
            [[2, 3, 4, 1], [2, 2, 3, 2], [3, 3, 4, 2]],
            [[0, 3, 3, 1], [2, 3, 2, 2], [1, 3, 3, 2]],
            [[2, 3, 3, 1], [2, 1, 2, 2], [3, 4, 3, 2]],
        ])
        result = transfer.paired_fields(counts)
        self.assertEqual(result["g_to_w_threshold_only_observed"], 1)
        self.assertEqual(result["g_to_w_threshold_only_n"], 1)
        self.assertEqual(result["g_to_w_answer_only_n"], 1)
        self.assertEqual(result["g_to_w_both_n"], 2)
        self.assertEqual(result["g_to_w_threshold_and_both_n"], 1)
        self.assertEqual(result["w_to_g_both_n"], 1)
        self.assertEqual(result["w_to_g_threshold_only_n"], 0)
        self.assertEqual(result["w_to_g_answer_only_n"], 0)
        effects = transfer.effect_fields(counts)
        self.assertEqual(effects["both_micro_tp_observed"], 1)
        self.assertAlmostEqual(effects["both_micro_tp_mean"], 1 / 3)
        self.assertAlmostEqual(effects["threshold_at_w_fp_mean"], -2 / 3)

    def test_persistence_detects_changed_or_missing_artifacts(self):
        with TemporaryDirectory(dir="/tmp") as tmp:
            path = Path(tmp) / "results" / "test.csv"
            with self.assertRaisesRegex(ValueError, "artifact"):
                transfer.persist(path, b"a", True)
            self.assertFalse(path.exists())
            self.assertEqual(transfer.persist(path, b"a", False), transfer.persist(path, b"a", True))
            for verify in (False, True):
                with self.assertRaisesRegex(ValueError, "artifact"):
                    transfer.persist(path, b"b", verify)
            self.assertEqual(path.read_bytes(), b"a")


if __name__ == "__main__":
    unittest.main()
