import json
import unittest

import numpy as np
import torch
from torch.nn import functional as F

import extra_routes as extra
import routes


def _fixture():
    rng = torch.Generator().manual_seed(613)
    n = routes.CELLS
    x = F.normalize(torch.randn(n, 12, generator=rng), dim=1)
    bank = F.normalize(torch.randn(12 * n, 12, generator=rng), dim=1)
    distances = 1.0 - (x @ bank.T).clamp(-1, 1)
    indices = distances.argsort(dim=1, stable=True)[:, :1024].contiguous()
    per_image_d, per_image_i = distances.reshape(n, 12, n).min(dim=-1)
    per_image_i += n * torch.arange(12)
    distinct = per_image_i.gather(1, per_image_d.argsort(dim=1, stable=True))
    a0 = distances.gather(1, indices[:, :1])[:, 0]
    return dict(
        x=x, bank=bank, indices=indices, a0=a0, sim=x @ x.T,
        a16=torch.randint(0, 8, (n,), generator=rng).float() / 8,
        ref16=torch.rand(n, generator=rng) * 2 - 1, distinct=distinct,
    )


class ExtensionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.inputs = _fixture()
        cls.orders, cls.diagnostics = extra.select(**cls.inputs)

    def test_grid_ids_budget_and_diagnostics(self):
        self.assertEqual(len(extra.GRID), 51)
        self.assertEqual(list(dict.fromkeys(family for family, _ in extra.GRID.values())), list("KGTIPWLM"))
        self.assertEqual(list(self.orders), [*extra.GRID, *extra.ANCHORS])
        self.assertEqual(list(self.orders), list(self.diagnostics))
        self.assertEqual(extra.GRID["K_1024"], ("K", 1024))
        self.assertEqual(extra.GRID["P_1"], ("P", 1))
        self.assertEqual(extra.GRID["W_2"], ("W", 2))
        self.assertEqual(extra.GRID["M_0p9375"], ("M", 0.9375))
        for order in self.orders.values():
            self.assertEqual(order.dtype, np.int64)
            self.assertEqual(order.shape, (192,))
            self.assertEqual(np.unique(order).size, 192)
            self.assertGreaterEqual(order.min(), 0)
            self.assertLess(order.max(), 576)
        json.dumps(self.diagnostics, allow_nan=False)

    def test_all_seven_anchors_are_exact_frozen_trajectories(self):
        args = self.inputs
        old = routes.select_routes(
            sim=args["sim"], a0=args["a0"], unit_merger=args["x"], unit_bank=args["bank"],
            nn_indices=args["indices"][:, :20], layer_anomaly={16: args["a16"]},
            reference16=args["ref16"], config_ids=tuple(extra.ANCHORS),
        )
        for arm in extra.ANCHORS:
            with self.subTest(arm=arm):
                np.testing.assert_array_equal(self.orders[arm], old.orders[arm])

    def test_residual_families_use_the_declared_centers(self):
        args = self.inputs
        gram, distance, a0 = routes._image_scores(args["sim"], args["a0"])
        x, bank = args["x"], args["bank"]

        def mean(ids, count):
            total = bank[ids[:, 0]].clone()
            for index in range(1, count):
                total = total + bank[ids[:, index]]
            return total / count

        cases = {
            "K_1024": mean(args["indices"], 1024),
            "G_1": bank.mean(dim=0),
            "T_0p9375": 0.9375 * mean(args["indices"], 10),
            "I_12": mean(args["distinct"], 12),
        }
        for arm, center in cases.items():
            with self.subTest(arm=arm):
                raw = x - center
                norms = raw.norm(dim=1, keepdim=True)
                expected_direction = torch.where(norms < 1e-8, x, raw / norms.clamp_min(1e-8))
                residual = (1.0 - expected_direction @ expected_direction.T).numpy()
                expected = routes._trajectory(gram, distance, a0, k=192, residual=residual)[0]
                np.testing.assert_array_equal(self.orders[arm], expected)

    def test_scores_endpoint_ties_and_residual_fallback(self):
        a16 = np.array([0.25, 0.25, 0, 1], dtype=np.float32)
        a0 = -a16
        expected = extra._rank_mix(routes._ranks_twice(a0), routes._ranks_twice(a16), 0.5)
        np.testing.assert_array_equal(expected, np.full(4, 0.5, dtype=np.float32))
        expected = extra._rank_mix(routes._ranks_twice(a0), routes._ranks_twice(a16), 0.75)
        np.testing.assert_array_equal(expected, routes._rank_mix(a0, a16, 0.75))
        rows = torch.zeros(routes.CELLS, 2)
        rows[:, 0] = 1
        residual, fallback = extra._residual_distance(rows, rows.clone(), 1)
        np.testing.assert_array_equal(residual, np.zeros_like(residual))
        self.assertEqual(fallback, routes.CELLS)
        scores = (self.inputs["a16"] * self.inputs["ref16"]).numpy()
        np.testing.assert_array_equal(self.orders["P_1"], routes._stable_top(scores, 192))

    def test_indices_require_fixed_shapes_and_bounds(self):
        args = self.inputs
        with self.assertRaisesRegex(ValueError, "indices must be long"):
            extra.select(**dict(args, indices=args["indices"][:, :512]))
        invalid = args["distinct"].clone()
        invalid[5, 4] = len(args["bank"])
        with self.assertRaisesRegex(ValueError, "distinct contains a bank row"):
            extra.select(**dict(args, distinct=invalid))


if __name__ == "__main__":
    unittest.main()
