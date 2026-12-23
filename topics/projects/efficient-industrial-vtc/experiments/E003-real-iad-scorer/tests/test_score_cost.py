import collections
import unittest
from unittest.mock import patch

import torch

import score_cost
from s0.geometry import WIDTH
from s0.head import HEADS
from s0.recipe4096 import NormalizedS0Head


class ScoreCostTests(unittest.TestCase):
    def test_bf16_b1_decomposition_matches_original_in_autocast_context(self):
        grid = score_cost.TRAIN_GRID
        generator = torch.Generator().manual_seed(42)
        rows = torch.randn((2, grid.n, WIDTH), generator=generator).bfloat16()
        snapshot = rows.clone()
        heads = {kind: NormalizedS0Head(kind).eval().requires_grad_(False) for kind in HEADS}
        with torch.inference_mode(), torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            verification = score_cost.verify_decomposition(heads, rows)
            for kind, head in heads.items():
                with self.subTest(kind=kind):
                    marks = []
                    actual = score_cost.decomposed(head, rows[0], lambda: marks.append(None))
                    self.assertEqual(actual.dtype, torch.float32)
                    self.assertEqual(actual.shape, (576,))
                    self.assertEqual(len(marks), 6 if kind == "pointwise" else 7)
                    self.assertEqual(verification[kind]["views"], 2)
                    self.assertEqual(verification[kind]["original_sha256"], verification[kind]["decomposed_sha256"])
        self.assertTrue(torch.equal(rows, snapshot))

    def test_byte_verifier_rejects_signed_zero_difference(self):
        rows = torch.zeros((1, score_cost.TRAIN_GRID.n, WIDTH), dtype=torch.bfloat16)
        head = NormalizedS0Head("pointwise").eval().requires_grad_(False)
        with torch.inference_mode():
            for param in head.parameters():
                param.zero_()
            original = head(rows[0], score_cost.TRAIN_GRID)
            changed = original.clone()
            changed[0] = -0.0
            self.assertTrue(torch.equal(original, changed))
            with patch.object(score_cost, "decomposed", return_value=changed):
                with self.assertRaisesRegex(ValueError, "differ bytewise"):
                    score_cost.verify_decomposition({"pointwise": head}, rows)

    def test_mathematical_aggregation_and_linear_macs(self):
        pointwise, local, global_ = (score_cost.analytic_cost(NormalizedS0Head(kind)) for kind in HEADS)
        self.assertEqual([x["parameters"] for x in (pointwise, local, global_)], [466177, 466049, 466049])
        self.assertEqual([x["linear1_macs"] for x in (pointwise, local, global_)], [264241152] * 3)
        self.assertEqual([x["linear2_macs"] for x in (pointwise, local, global_)], [73728, 36864, 36864])
        self.assertEqual([x["linear_macs_total"] for x in (pointwise, local, global_)], [264314880, 264278016, 264278016])
        self.assertIsNone(pointwise["aggregation"])
        self.assertEqual(local["aggregation"], dict(neighbor_terms=4324, adds=13432832, scales=2064384,
                                                   residual_subtractions=2064384, concat_output_elements=4128768))
        self.assertEqual(global_["aggregation"], dict(neighbor_terms=576, adds=2060800, scales=3584,
                                                     residual_subtractions=2064384, concat_output_elements=4128768))

    def test_measurement_order_covers_each_view_and_balances_head_position(self):
        front = list(score_cost.measurement_order(1, 512))
        back = list(score_cost.measurement_order(2, 512))
        self.assertEqual([index for index, _ in front], list(range(512)))
        self.assertEqual(back, [(index, order[::-1]) for index, order in reversed(front)])
        for round_order in (front, back):
            for slot in range(3):
                counts = collections.Counter(order[slot] for _, order in round_order)
                self.assertEqual(set(counts), set(HEADS))
                self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)


if __name__ == "__main__":
    unittest.main()
