"""U1 CPU checks with synthetic inputs, no checkpoint or dataset."""
import hashlib
import json
import math
from types import SimpleNamespace
import unittest

import torch
from torch import nn

from e002.config import NO, YES
from e002.inc_shared_tangent import ARMS, NONE, geometry, nominate
from e002.lm import LM
from e002.main_table import candidates


class ToyText(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(_attn_implementation="sdpa")
        self.scale = nn.Parameter(torch.tensor(.5, dtype=torch.bfloat16))

    def forward(self, inputs_embeds, position_ids, use_cache, return_dict):
        # Only the last row reads the query. The derivative for each query
        # coordinate is exactly half of the corresponding logit derivative.
        result = torch.zeros_like(inputs_embeds[:, :, :6])
        result[:, -1] = inputs_embeds[:, :, :6].sum(dim=1) * self.scale + position_ids[0, 0, -1]
        return SimpleNamespace(last_hidden_state=result)


class NominationTests(unittest.TestCase):
    def setUp(self):
        lm = LM.__new__(LM)
        lm.model = nn.Module()
        lm.model.text = lm.text = ToyText()
        lm.model.lm_head = nn.Linear(6, YES + 1, bias=False, dtype=torch.bfloat16)
        lm.model.eval().requires_grad_(False)
        weight = lm.model.lm_head.weight.zero_()
        weight[[YES, NO, 32, 33, 34, 35]] = torch.eye(6, dtype=torch.bfloat16)
        self.lm = lm
        with torch.inference_mode():
            x = torch.zeros(1, 32, 3584, dtype=torch.bfloat16)
            x[0, 3, :6] = torch.tensor([4, 2, -2, 6, 2, 4])
            self.packed = SimpleNamespace(embeds=x, query_rows=torch.arange(17, 29),
                                          pos=torch.arange(32).expand(3, 1, -1), pred_row=31)

    def test_scores_and_input_gradient(self):
        lm, packed = self.lm, self.packed
        before = packed.embeds.clone()
        weights = [p.clone() for p in lm.model.parameters()]
        for target in ("Yes", "No"):
            q = dict(kind="binary", truth_letter=target)
            with torch.inference_mode():
                g, m = nominate(lm, packed, q)
            self.assertEqual(g.shape, (12, 3584))
            self.assertEqual((g.device.type, g.dtype, g.requires_grad), ("cpu", torch.float32, False))
            expected = torch.zeros_like(g)
            expected[:, :2] = torch.tensor([.5, -.5]) * (1 if target == "Yes" else -1)
            self.assertTrue(torch.equal(g, expected))
            self.assertAlmostEqual(m["margin"], 1 if target == "Yes" else -1, places=6)
            self.assertEqual(m["grad_sha256"], hashlib.sha256(g.numpy().tobytes()).hexdigest())
            self.assertEqual(m["grad_row_norm"], g.double().norm(dim=1).tolist())
            scores = lm.answer(packed, 1, candidates=candidates(q)).scores
            self.assertEqual(m["scores"], dict(zip(("Yes", "No"), scores.tolist())))
            json.dumps(m, allow_nan=False)
        for p, original in zip(lm.model.parameters(), weights):
            self.assertIsNone(p.grad)
            self.assertFalse(p.requires_grad)
            self.assertTrue(torch.equal(p, original))
        self.assertTrue(torch.equal(packed.embeds, before))

    def test_competitors_for_visible_and_normal(self):
        menu = {"A": "CH", "C": "PS", "B": NONE, "D": "AK"}
        for target in ("D", "B"):
            q = dict(kind="type", options=dict(menu), menu=menu, truth_letter=target, truth_semantic=menu[target])
            g, m = nominate(self.lm, self.packed, q)
            scores = self.lm.answer(self.packed, 1, candidates=candidates(q)).scores
            self.assertEqual(m["scores"], dict(zip(menu, scores.tolist())))
            rivals = ["A", "C"] if target == "D" else ["A", "C", "D"]
            self.assertEqual(m["rivals"], rivals)
            values = m["scores"]
            expected = values[target] - math.log(sum(math.exp(values[k]) for k in rivals))
            self.assertAlmostEqual(m["margin"], expected, places=6)
            # The common log-softmax denominator cancels up to FP32 roundoff.
            expected_none = torch.full((12,), 0 if target == "D" else .5, dtype=g.dtype)
            torch.testing.assert_close(g[:, 3], expected_none, atol=1e-7, rtol=0)
            self.assertTrue((g[:, 2] < 0).all())

    def test_refuses_trainable_model(self):
        self.lm.text.scale.requires_grad_(True)
        with self.assertRaises(ValueError):
            nominate(self.lm, self.packed, dict(kind="binary", truth_letter="Yes"))


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.x = torch.zeros(12, 3584, dtype=torch.bfloat16)
        self.x[:, 0] = torch.arange(1, 13)
        self.other = torch.zeros_like(self.x)
        self.other[:, 1] = 3
        self.own, self.donor = {}, {}
        for i, k in enumerate("btl"):
            g = torch.zeros_like(self.x, dtype=torch.float32)
            g[:, 0] = 7
            g[:, 2 + i] = i + 1
            self.own[k] = g
            h = torch.zeros_like(g)
            h[:, 0], h[:, 1] = (i + 1) * 11, 9
            h[torch.arange(12), 5 + 12 * i + torch.arange(12)] = 1
            self.donor[k] = h
        self.order = [3, 5, 2, 0, 4, 8, 10, 7, 6, 11, 1, 9]
        self.other_order = [11, 1, 2, 7, 6, 8, 0, 3, 9, 5, 4, 10]

    def run_geometry(self):
        return geometry(self.x, self.other, self.own, self.donor, self.order, self.other_order)

    def test_rotation_rank_alignment_and_mixtures(self):
        arms, dose = self.run_geometry()
        self.assertEqual(tuple(arms), ARMS)
        self.assertEqual(tuple(dose), ARMS)
        self.assertEqual(len(arms), 21)
        self.assertTrue(torch.equal(arms["a"], self.x))
        self.assertEqual(dose["a"]["changed_rows"], 0)
        self.assertEqual(dose["a"]["angle_max"], 0)
        json.dumps(dose, allow_nan=False)
        for row, src in zip(self.order, self.other_order):
            for name, cols in dict(b=[2], t=[3], l=[4], j=[2, 3, 4], bt=[2, 3], bl=[2, 4],
                                   db=[5 + src], dt=[17 + src], dl=[29 + src],
                                   dj=[5 + src, 17 + src, 29 + src]).items():
                for sign in "+-":
                    arm = name + sign
                    expected = self.x[row].double() * math.cos(1 / 64)
                    expected[cols] = (row + 1) * math.sin(1 / 64) / math.sqrt(len(cols)) * (1 if sign == "+" else -1)
                    self.assertTrue(torch.equal(arms[arm][row], expected.bfloat16()))
                    self.assertEqual(dose[arm]["changed_rows"], 12)
                    angle = math.acos(float(arms[arm][row, 0]) / float(arms[arm][row].double().norm()))
                    self.assertAlmostEqual(dose[arm]["angle"][row], angle, places=10)
                    self.assertAlmostEqual(angle, 1 / 64, delta=.0001)

    def test_invalid_order_radial_gradient_cancellation_and_donor_projection(self):
        self.order[1] = self.order[0]
        with self.assertRaises(ValueError):
            self.run_geometry()
        self.order[1] = 5
        self.own["t"][0] = self.x[0]
        with self.assertRaises(ValueError):
            self.run_geometry()
        self.own["t"][0] = -self.own["b"][0]
        with self.assertRaises(ValueError):
            self.run_geometry()
        self.own["t"][0] = self.own["t"][1]
        self.donor["l"][7] = self.x[7]
        with self.assertRaises(ValueError):
            self.run_geometry()

    def test_dense_rows_measure_after_rounding(self):
        rng = torch.Generator().manual_seed(7)
        def sample():
            return torch.randn(self.x.shape, generator=rng)

        x, y = sample().bfloat16(), sample().bfloat16()
        grads = {k: sample() for k in "btl"}
        donor = {k: sample() for k in "btl"}
        arms, dose = geometry(x, y, grads, donor, self.order, self.other_order)
        for arm, z in arms.items():
            self.assertEqual(z.dtype, torch.bfloat16)
            d = dose[arm]
            error = (z.double().norm(dim=1) / x.double().norm(dim=1) - 1).abs()
            self.assertEqual(d["norm_error_max"], float(error.max()))
            self.assertEqual(d["delta_l2"], (z.double() - x.double()).norm(dim=1).tolist())
            if arm == "a":
                self.assertEqual(d["angle_mean"], 0.)
            else:
                self.assertGreater(d["angle_min"], .014)
                self.assertLess(d["angle_max"], .017)


if __name__ == "__main__":
    unittest.main()
