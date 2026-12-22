"""CPU checks for E009's inherited selectors and compacted input contract."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import routing


class RoutingTests(unittest.TestCase):
    def test_fixed_budget_and_text_positions(self):
        ids = torch.tensor([[7, 8, *([routing.IMAGE_TOKEN] * routing.CELLS), 9, 10]])
        chosen = np.arange(510, -1, -2)
        keep = routing.token_positions(ids, chosen)
        self.assertEqual(len(keep), 260)
        self.assertEqual(keep.tolist(), [0, 1, *range(2, 513, 2), 578, 579])
        self.assertEqual(routing.token_positions(ids, None).tolist(), list(range(580)))
        bad = chosen.copy()
        bad[0] = bad[1]
        with self.assertRaises(ValueError):
            routing.token_positions(ids, bad)
        with self.assertRaises(ValueError):
            routing.ordered_indices(np.arange(255))
        with self.assertRaises(ValueError):
            routing.ordered_indices(np.arange(321, 577))

    def test_p61_scaled_boundaries(self):
        spec = routing.P61
        signals = dict.fromkeys(routing.SIGNALS, 0.0)
        signals.update(pkb=np.nextafter(spec["t"], -np.inf), ms=np.nextafter(.75, -np.inf))
        diverge = np.zeros(routing.KEEP, dtype=np.int64)
        decide = lambda: routing.p61_decision(signals, diverge, routing.KEEP)
        initial = decide()
        self.assertEqual(initial["action"], "X_RO_2_LR")
        self.assertEqual(initial["prefix_position"], 237)
        self.assertEqual(initial["swap_threshold"], 5)
        self.assertEqual(initial["cp_pair"], [64, 256])
        signals["ms"] = .75
        self.assertEqual(decide()["action"], "X_RO_2_FO")
        signals.update(pkb=spec["t"], cp31=np.nextafter(spec["u"], -np.inf))
        self.assertEqual(decide()["action"], "A5_side_3")
        signals["cp31"] = spec["u"]
        diverge[236] = 4
        diverge[237] = 5
        self.assertEqual(decide()["action"], "X_OO_8_FR")
        diverge[236] = 5
        self.assertEqual(decide()["action"], "X_OO_8_FO")

    def test_dino_alignment_and_score_ties(self):
        raw = np.zeros((48, 48), dtype=np.float32)
        raw[47, 46] = 10
        raw[0, 3] = 8
        raw[14, 11] = 7
        pooled = routing.dino_map(raw)
        self.assertEqual(pooled[23, 23], 10)
        self.assertEqual(pooled[0, 1], 8)
        self.assertEqual(pooled[7, 5], 7)
        self.assertEqual(routing.select.stable_top(pooled.ravel(), 6).tolist(),
                         [575, 1, 173, 0, 2, 3])
        np.testing.assert_array_equal(
            routing.ap_map(np.array([.5, .5, .5], np.float32), np.array([-1, 0, 1], np.float32)),
            np.array([0, .25, .5], np.float32),
        )

    def test_reference_binding_rejects_duplicate_and_cross_product_ids(self):
        row = dict(id="one", sha256="image1", pixel_sha="decoded1", source="VisA", category="candle")
        other = dict(row, id="two", sha256="image2", pixel_sha="decoded2")
        self.assertEqual([ref["id"] for ref in routing.reference_binding([other, row])], ["two", "one"])
        for bad in (row, dict(other, source="MVTec"), dict(other, split="test"), dict(other, gold=1)):
            with self.assertRaises(ValueError):
                routing.reference_binding([row, bad])

    def test_divprune_trajectory_keeps_unique_original_rows_on_ties(self):
        gram = np.ones((routing.CELLS, routing.CELLS), dtype=np.float32)
        with tempfile.TemporaryDirectory(prefix="e009-select-") as working:
            with patch.object(routing.select, "R", Path(working)):
                routing.select._kernel.cache_clear()
                try:
                    order, _ = routing.select.trajectory(
                        routing.GRID, routing.GRID, np.float32(1) - gram, gram,
                        np.zeros(routing.CELLS, dtype=np.float32), k=routing.KEEP, lam=0.0,
                    )
                finally:
                    routing.select._kernel.cache_clear()
        np.testing.assert_array_equal(routing.ordered_indices(order), np.arange(256))


if __name__ == "__main__":
    unittest.main()
