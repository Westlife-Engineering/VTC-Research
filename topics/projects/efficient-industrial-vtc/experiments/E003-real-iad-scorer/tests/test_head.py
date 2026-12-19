import unittest

import torch
from torch.func import functional_call
from torch.nn import functional as F

from s0.geometry import Grid, WIDTH
from s0.head import (
    HEADS, S0Head, budget_count, image_scores, local_mean, mask_loss,
    peak_quadrant, rank_rows, select_rows, selected_mean,
)


class HeadTests(unittest.TestCase):
    def test_local_mean_clips_each_boundary_and_excludes_center(self):
        rows = torch.arange(12, dtype=torch.float64).reshape(1, 6, 2)
        grid = Grid(2, 3)
        groups = [[1, 3, 4], [0, 2, 3, 4, 5], [1, 4, 5], [0, 1, 4], [0, 1, 2, 3, 5], [1, 2, 4]]
        expected = torch.stack([rows[0, ids].mean(dim=0) for ids in groups]).unsqueeze(0)
        torch.testing.assert_close(local_mean(rows, grid), expected)
        torch.testing.assert_close(local_mean(rows[:, :1], Grid(1, 1)), rows[:, :1])
        one_dimensional = torch.tensor([1.0, 2.0, 4.0]).reshape(1, 3, 1)
        torch.testing.assert_close(
            local_mean(one_dimensional, Grid(1, 3)), torch.tensor([2.0, 2.5, 2.0]).reshape(1, 3, 1)
        )

    def test_head_parameter_counts_and_expected_mlp_inputs(self):
        grid = Grid(2, 3)
        rows = torch.arange(grid.n, dtype=torch.float32).reshape(-1, 1).expand(-1, WIDTH)
        for kind, parameters in zip(HEADS, (459009, 458881, 458881), strict=True):
            with self.subTest(kind=kind):
                module = S0Head(kind).eval()
                self.assertEqual(sum(p.numel() for p in module.parameters()), parameters)
                mlp_input = []
                handle = module.mlp[0].register_forward_pre_hook(lambda _m, args: mlp_input.append(args[0]))
                try:
                    self.assertEqual(module(rows, grid).shape, (grid.n,))
                finally:
                    handle.remove()
                torch.testing.assert_close(mlp_input[0][0, :, :WIDTH], rows)
                if kind == "local":
                    expected = torch.tensor([-8/3, -9/5, -4/3, 4/3, 9/5, 8/3])
                    torch.testing.assert_close(mlp_input[0][0, :, WIDTH], expected)
                if kind == "global":
                    torch.testing.assert_close(mlp_input[0][0, :, WIDTH], rows[:, 0] - 2.5)
                torch.testing.assert_close(
                    module(torch.stack((rows, 10 * rows + 5)), grid)[0], module(rows, grid)
                )

    def test_weighted_bce_hard_and_soft(self):
        logits = torch.tensor([[0.5, 0.0, -0.9], [-0.3, 0.9, 1.3]], dtype=torch.float64)
        coverage = torch.tensor([[0.2, 0.0, 0.8], [0.0, 1.0, 0.0]], dtype=torch.float64)
        for soft in (False, True):
            y = coverage if soft else (coverage > 0).double()
            oracle = (2.5 * y * F.softplus(-logits) + (1 - y) * F.softplus(logits)).mean(1).mean()
            torch.testing.assert_close(mask_loss(logits, coverage, 2.5, soft=soft), oracle)

    def test_gradient_matches_finite_differences_and_features_stay_frozen(self):
        torch.manual_seed(3)
        grid = Grid(2, 2)
        rows = torch.randn(1, grid.n, WIDTH, dtype=torch.float64, requires_grad=True)
        coverage = torch.tensor([[0.0, 0.1, 1.0, 0.0]], dtype=torch.float64, requires_grad=True)
        for kind in HEADS:
            with self.subTest(kind=kind):
                module = S0Head(kind).double()
                params = dict(module.named_parameters())
                first, last = "mlp.0.weight", "mlp.2.bias"

                def objective(delta):
                    overrides = dict(params)
                    selector = torch.zeros_like(params[first])
                    selector[0, 0] = 1
                    overrides[first] = params[first] + delta[0] * selector
                    overrides[last] = params[last] + delta[1]
                    return mask_loss(
                        functional_call(module, overrides, (rows, grid)), coverage, 2.5,
                        soft=kind == "global",
                    )

                delta = torch.zeros(2, dtype=torch.float64, requires_grad=True)
                self.assertTrue(torch.autograd.gradcheck(objective, (delta,), eps=1e-6))
                objective(delta).backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters()))
                self.assertIsNone(rows.grad)
                self.assertIsNone(coverage.grad)

    def test_invalid_shapes_nonfinite_scores_and_masks(self):
        grid = Grid(1, 2)
        module = S0Head("pointwise")
        with self.assertRaises(ValueError):
            S0Head("metadata")
        for rows in (torch.zeros(0, 2, WIDTH), torch.zeros(2, WIDTH - 1), torch.zeros(1, WIDTH)):
            with self.assertRaises(ValueError):
                module(rows, grid)
        logits, coverage = torch.zeros(1, 2), torch.zeros(1, 2)
        for invalid in (torch.tensor([[0.0, -0.1]]), torch.tensor([[float("nan"), 0.0]]), coverage.T):
            with self.assertRaises(ValueError):
                mask_loss(logits, invalid, 1)
        with self.assertRaises(ValueError):
            mask_loss(logits, coverage, 0)
        with self.assertRaises(ValueError):
            rank_rows(torch.tensor([0.0, float("nan")]))
        with self.assertRaises(ValueError):
            select_rows(torch.tensor([0, 0]), 1)

    def test_stable_ties_budget_nesting_and_fixed_order_readouts(self):
        scores = torch.zeros(576)
        scores[55] = 1
        scores[40] = 1
        rank = rank_rows(scores)
        self.assertEqual(rank[:4].tolist(), [40, 55, 0, 1])
        keep192 = select_rows(rank, budget_count(len(scores), 3))
        keep72 = select_rows(rank, budget_count(len(scores), 8))
        self.assertEqual((len(keep192), len(keep72)), (192, 72))
        self.assertTrue((keep192.diff() > 0).all() and (keep72.diff() > 0).all())
        self.assertTrue(set(keep72.tolist()).issubset(keep192.tolist()))
        self.assertEqual(budget_count(20, 8), 3)
        with self.assertRaisesRegex(ValueError, "retains no"):
            budget_count(1, 8)
        self.assertEqual(peak_quadrant(scores, Grid(24, 24)), "top-right")
        peak, top = image_scores(scores)
        self.assertEqual(peak.item(), 1.0)
        self.assertAlmostEqual(top.item(), 2 / 6)
        rows = torch.arange(len(scores)).view(-1, 1).float().expand(-1, WIDTH)
        pooled = selected_mean(rows, rank, 2)
        self.assertTrue(torch.equal(pooled, torch.full((WIDTH,), 47.5)))
