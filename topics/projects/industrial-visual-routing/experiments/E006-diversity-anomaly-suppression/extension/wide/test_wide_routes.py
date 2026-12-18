"""CPU fixtures for the wide E006 route selector."""

import json
import unittest

import numpy as np
import torch

import wide_routes
import features6
import routes


class WideRoutesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = torch.Generator().manual_seed(706)
        x = features6.normalize(torch.randn(routes.CELLS, 9, generator=rng))
        bank = features6.normalize(torch.randn(53, 9, generator=rng))
        a0, dist, indices = features6.stable_neighbors(x, bank, k=len(bank), block=17)
        cls.inputs = dict(x=x, bank=bank, indices=indices, dist=dist, a0=a0, sim=x @ x.T)
        cls.gram, cls.distance, cls.a0 = routes._image_scores(cls.inputs["sim"], a0)

    def frozen(self, *arms):
        args = self.inputs
        return routes.select_routes(
            sim=args["sim"], a0=args["a0"], unit_merger=args["x"], unit_bank=args["bank"],
            nn_distances=args["dist"][:, :20], nn_indices=args["indices"][:, :20],
            config_ids=arms,
        )

    def test_frozen_anchor_orders_and_diagnostics(self):
        specs = {
            "D1_neighbors_1": ("D1", 1),
            "D1_neighbors_5": ("D1", 5),
            "D1_neighbors_10": ("D1", 10),
            "A1_neighbors_5": ("A1", 5),
            "A1_neighbors_20": ("A1", 20),
            "B1": ("fixed", 0.1),
            "B_progress_linear_max_0p2": ("linear", 0.2),
            "B_progress_linear_max_1": ("linear", 1),
        }
        expected = self.frozen(*specs)
        orders, diagnostics = wide_routes.select(**self.inputs, specs=specs)
        for arm in specs:
            with self.subTest(arm=arm):
                np.testing.assert_array_equal(orders[arm], expected.orders[arm])
                self.assertEqual(diagnostics[arm], expected.diagnostics[arm])

    def test_a1_top20_signal_and_full_bank_mean(self):
        args = self.inputs
        _, top20, top20_ids = features6.stable_neighbors(args["x"], args["bank"], k=20, block=17)
        torch.testing.assert_close(top20, args["dist"][:, :20], rtol=0, atol=0)
        torch.testing.assert_close(top20_ids, args["indices"][:, :20], rtol=0, atol=0)
        raw20 = self.frozen("A1_neighbors_20").anomalies["a1_k20"]
        wide_raw20 = args["dist"].numpy()[:, :20].mean(axis=1, dtype=np.float32)
        np.testing.assert_array_equal(wide_raw20, raw20)
        specs = {"top20": ("A1", 20), "all": ("A1", len(args["bank"]))}
        orders, diagnostics = wide_routes.select(**args, specs=specs)
        full_raw = args["dist"].numpy().mean(axis=1, dtype=np.float32)
        ordered = np.argsort(full_raw, kind="stable")
        expected_scores = np.empty_like(self.a0)
        expected_scores[ordered] = np.sort(self.a0, kind="stable")
        expected = routes._trajectory(self.gram, self.distance, expected_scores, k=routes.BUDGET)[0]
        np.testing.assert_array_equal(orders["all"], expected)
        np.testing.assert_array_equal(orders["top20"], self.frozen("A1_neighbors_20").orders["A1_neighbors_20"])
        self.assertEqual(diagnostics["all"], {"rank_scale_fallback": 0})

    def test_d1_outside_frozen_grid_uses_ordered_fp32_sum(self):
        args = self.inputs
        width = len(args["bank"])
        total = torch.zeros_like(args["x"])
        for ids in args["indices"].unbind(dim=1):
            total += args["bank"][ids]
        residual = args["x"] - total / width
        direction = torch.nn.functional.normalize(residual, dim=1, eps=routes.EPS)
        expected, _, steps, _ = routes._trajectory(
            self.gram, self.distance, self.a0, k=routes.BUDGET,
            residual=(1 - direction @ direction.T).numpy(),
        )
        orders, diagnostics = wide_routes.select(**args, specs={"all": ("D1", width)})
        np.testing.assert_array_equal(orders["all"], expected)
        self.assertEqual(diagnostics["all"], {
            "rank_scale_fallback_steps": steps, "small_residual_fallback_cells": 0,
        })

    def test_neighbor_maxima_and_constant_signal_fallbacks(self):
        cells, width = routes.CELLS, 18432
        unit = torch.tensor([[1.0]])
        x, bank = unit.expand(cells, -1), unit.expand(width, -1)
        # All bank rows tie at distance zero, so the full stable ordering is the bank order.
        indices = torch.arange(width).expand(cells, -1)
        dist = torch.zeros(1, width).expand(cells, -1)
        args = dict(x=x, bank=bank, indices=indices, dist=dist, a0=dist[:, 0], sim=x @ x.T)
        specs = {"d1": ("D1", 4096), "a1": ("A1", width)}
        orders, diagnostics = wide_routes.select(**args, specs=specs)
        expected = np.arange(routes.BUDGET, dtype=np.int64)
        for actual in orders.values():
            np.testing.assert_array_equal(actual, expected)
        self.assertEqual(diagnostics["d1"], {
            "rank_scale_fallback_steps": routes.BUDGET, "small_residual_fallback_cells": cells,
        })
        self.assertEqual(diagnostics["a1"], {"rank_scale_fallback": 1})
        for family, value in (("D1", 4097), ("A1", width + 1)):
            with self.subTest(family=family), self.assertRaisesRegex(ValueError, "count must be"):
                wide_routes.select(**args, specs={"arm": (family, value)})

    def test_beta_zero_and_upper_endpoints(self):
        budget = routes.BUDGET
        specs = {
            "fixed_zero": ("fixed", 0),
            "linear_zero": ("linear", 0),
            "fixed_max": ("fixed", 2**30),
            "linear_max": ("linear", 2**30),
        }
        orders, diagnostics = wide_routes.select(**self.inputs, specs=specs)
        static = routes.select_e005(sim=self.inputs["sim"], a0=self.inputs["a0"], methods="ST")["ST"]
        for name in ("fixed_zero", "linear_zero"):
            np.testing.assert_array_equal(orders[name], static)
        fixed = np.full(budget, 2**30, dtype=np.float32)
        linear = ((np.arange(budget, dtype=np.float64) / (budget - 1)) * 2**30).astype(np.float32)
        for name, beta in (("fixed_max", fixed), ("linear_max", linear)):
            with self.subTest(name=name):
                expected, _, _, stats = routes._trajectory(
                    self.gram, self.distance, self.a0, k=budget, beta=beta, penalty=True,
                )
                np.testing.assert_array_equal(orders[name], expected)
                self.assertEqual(diagnostics[name], {"penalty": routes._penalty_summary(stats)})

    def test_lambda_frozen_endpoints_and_max(self):
        args = self.inputs
        specs = {"zero": ("lambda", 0), "base": ("lambda", 4), "max": ("lambda", 16384)}
        orders, diagnostics = wide_routes.select(**args, specs=specs)
        e005 = routes.select_e005(sim=args["sim"], a0=args["a0"], methods=("V", "ST"))
        np.testing.assert_array_equal(orders["zero"], e005["V"])
        np.testing.assert_array_equal(orders["base"], e005["ST"])
        expected = routes._trajectory(
            self.gram, self.distance, self.a0, k=routes.BUDGET, lam=16384,
        )[0]
        np.testing.assert_array_equal(orders["max"], expected)
        self.assertEqual(diagnostics, {name: {} for name in specs})

    def test_spec_order_aliases_raster_budget_and_strict_json(self):
        specs = {"first": ("A1", 20), "middle": ("D1", 5), "last": ("A1", 20), "beta": ("fixed", 1)}
        orders, diagnostics = wide_routes.select(**self.inputs, specs=specs)
        self.assertEqual(list(orders), list(specs))
        self.assertEqual(list(diagnostics), list(specs))
        for order in orders.values():
            self.assertEqual(order.shape, (routes.BUDGET,))
            self.assertEqual(order.dtype, np.dtype("int64"))
            self.assertEqual(np.unique(order).size, routes.BUDGET)
            self.assertTrue(((0 <= order) & (order < routes.CELLS)).all())
        np.testing.assert_array_equal(orders["first"], orders["last"])
        self.assertEqual(diagnostics["first"], diagnostics["last"])
        self.assertEqual(json.loads(json.dumps(diagnostics, allow_nan=False)), diagnostics)
        self.assertEqual(wide_routes.select(**self.inputs, specs={}), ({}, {}))

    def test_invalid_specs(self):
        bad = [
            [("a", ("A1", 20))],
            {None: ("A1", 20)},
            {"a": ["A1", 20]},
            {"a": ("unknown", 0)},
            {"a": ("D1", 0)},
            {"a": ("D1", True)},
            {"a": ("A1", 20.0)},
            {"a": ("A1", len(self.inputs["bank"]) + 1)},
            {"a": ("fixed", np.nan)},
            {"a": ("linear", np.inf)},
            {"a": ("linear", 2**30 + 1)},
            {"a": ("fixed", -1)},
            {"a": ("lambda", 16385)},
        ]
        for specs in bad:
            with self.subTest(specs=specs), self.assertRaises(ValueError):
                wide_routes.select(**self.inputs, specs=specs)

    def test_invalid_distances_and_indices(self):
        args = self.inputs
        idx, dist = args["indices"], args["dist"]
        duplicate = idx.clone()
        duplicate[0, 2] = duplicate[0, 0]
        out_of_bounds = idx.clone()
        out_of_bounds[0, 0] = len(args["bank"])
        unsorted = dist.clone()
        unsorted[0, -1] = 0
        tied = dist.clone()
        tied[0, 1] = tied[0, 0]
        bad_tie = idx.clone()
        bad_tie[0, :2] = idx[0, :2].sort(descending=True).values
        missing_a0 = dist.clone()
        missing_a0[0, 0] = 0
        nonfinite = dist.clone()
        nonfinite[0, -1] = float("nan")
        bad = [
            ({"indices": idx.to(torch.int32)}, "indices must be int64"),
            ({"indices": idx[:, :20]}, "indices must be int64"),
            ({"indices": duplicate}, "list every bank row once"),
            ({"indices": out_of_bounds}, "out-of-range bank row"),
            ({"dist": dist[:, :20]}, "dist must have shape"),
            ({"dist": dist.to(torch.float64)}, "dist must be FP32"),
            ({"dist": unsorted}, "sorted clamped distances"),
            ({"dist": missing_a0}, "beginning with A0"),
            ({"dist": nonfinite}, "sorted clamped distances"),
            ({"dist": tied, "indices": bad_tie}, "original bank row order"),
        ]
        for changes, message in bad:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                wide_routes.select(**{**args, **changes}, specs={"arm": ("A1", 20)})


if __name__ == "__main__":
    unittest.main()
