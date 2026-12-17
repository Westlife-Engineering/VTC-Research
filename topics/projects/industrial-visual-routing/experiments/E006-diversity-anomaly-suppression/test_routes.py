import importlib.util
import json
import unittest

import numpy as np
import torch
from torch.nn import functional as F

import routes


F32 = np.float32


def _load_e005():
    path = routes.HERE.parent / "E005-divprune-anomaly-routing" / "selector.py"
    spec = importlib.util.spec_from_file_location("e005_selector", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _reference(
    sim, anomaly, k, *, candidates=None, residual=None, weight=None, beta=None, high=None, limit=0,
):
    """Recompute diversity and coverage from the complete selected set each step."""
    n = len(anomaly)
    side = int(n ** 0.5)
    ids = np.arange(n)
    y, x = np.divmod(ids, side)
    near = (
        (np.abs(y[:, None] - y) <= 1) & (np.abs(x[:, None] - x) <= 1)
        & (ids[:, None] != ids)
    )
    region = 2 - ((y == 0) | (y == side - 1)).astype(int) - ((x == 0) | (x == side - 1))
    dist = F32(1) - sim
    secondary = F32(1) - residual if residual is not None else None
    active = ids.copy() if candidates is None else np.array(candidates)
    initial = np.ix_(active, active)
    first = dist[initial].copy()
    np.fill_diagonal(first, np.inf)
    if secondary is not None:
        second = secondary[initial].copy()
        np.fill_diagonal(second, np.inf)
    chosen = []
    pivots = []
    fallback = 0
    stats = np.zeros((2, 3, 5), dtype=np.float64)
    for t in range(k):
        base = dist[np.ix_(chosen, active)].min(axis=0) if chosen else first.min(axis=0)
        if secondary is not None or weight is not None:
            if secondary is not None:
                proposed = secondary[np.ix_(chosen, active)].min(axis=0) if chosen else second.min(axis=0)
            else:
                proposed = base * weight[active]
            if np.all(proposed == proposed[0]):
                fallback += 1
            else:
                priority_rank = sorted(range(len(active)), key=lambda j: (proposed[j], active[j]))
                ordered_base = sorted(base)
                base = base.copy()
                for rank, j in enumerate(priority_rank):
                    base[j] = ordered_base[rank]
        if chosen:
            selected = np.array(chosen)
            possible = np.maximum(F32(0), sim[np.ix_(selected, active)])
            neighbors = near[np.ix_(selected, active)]
            cover = (possible * neighbors * anomaly[selected, None]).max(axis=0)
            count = neighbors[high[selected].astype(bool)].sum(axis=0) if limit else 0
        else:
            cover = np.zeros(len(active), dtype=F32)
            count = 0
        intensity = np.broadcast_to(
            np.minimum(F32(1), np.asarray(count, dtype=F32) / F32(limit)) if limit
            else (beta[t] if beta is not None else F32(0)), len(active),
        )
        available = anomaly[active]
        removed = intensity * cover
        actual = np.minimum(available, removed)
        priority = base + F32(4) * np.maximum(F32(0), available - removed)
        pos = int(priority.argmax())
        for j, i in enumerate(active):
            row = [1, actual[j], actual[j] > 0, intensity[j] == 1, available[j] > 0 and removed[j] >= available[j]]
            stats[0, region[i]] += row
            if j == pos:
                stats[1, region[i]] += row
        chosen.append(active[pos])
        pivots.append(priority[pos])
        active = np.delete(active, pos)
    return np.asarray(chosen), np.asarray(pivots, dtype=F32), fallback, stats


def _full_inputs():
    rng = torch.Generator().manual_seed(17)
    n, width = routes.CELLS, 25
    merger = torch.randn(n, width, generator=rng).to(torch.bfloat16)
    bank = F.normalize(torch.randn(47, width, generator=rng), dim=1, eps=1e-8)
    unit = F.normalize(merger.float(), dim=1, eps=1e-8)
    distances = 1.0 - (unit @ bank.T).clamp(-1, 1)
    near = distances.argsort(dim=1, stable=True)[:, :20].contiguous()
    distances = distances.gather(1, near)
    return dict(
        merger=merger, first_merger=merger.clone(), unit_merger=unit, sim=unit @ unit.T,
        a0=distances[:, 0], nn_distances=distances, nn_indices=near, unit_bank=bank,
        layer_anomaly={key: torch.rand(n, generator=rng) for key in (8, 16, 24, 32)},
        reference16=torch.rand(n, generator=rng), patches16=torch.randn(n, 4, 32, generator=rng),
        a4={key: torch.rand(n, generator=rng) for key in (16, 32, 64, 128, 256)},
        a5={key: 2 * torch.rand(n, generator=rng) - 1 for key in (1, 3, 5)},
    )


class LegacyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.legacy = _load_e005()

    def test_e005_exact_orders_and_fp32_priorities(self):
        rng = torch.Generator().manual_seed(172)
        rows = torch.randn(64, 31, generator=rng)
        rows[1] = rows[0]
        rows[7] = rows[0]
        bank = torch.randn(31, 31, generator=rng)
        unit = self.legacy._normalize(rows)
        sim = unit @ unit.T
        a0 = self.legacy._anomaly(unit, bank)
        gram, distance, anomaly = routes._image_scores(sim, a0)
        k = 42
        old = routes.select_e005(sim=sim, a0=a0, k=k)
        for method in ("ST", "DY", "AN", "V"):
            with self.subTest(method=method):
                uses_prior = method != "V"
                legacy_order, legacy_trace = self.legacy.select(
                    rows, k, method, 4.0 if method in ("ST", "DY") else 0.0,
                    bank if uses_prior else None,
                )
                np.testing.assert_array_equal(old[method], legacy_order.numpy())
                if method != "AN":
                    beta = np.ones(k, dtype=F32) if method == "DY" else np.zeros(k, dtype=F32)
                    scores = anomaly if uses_prior else np.zeros_like(anomaly)
                    order, pivots, _, _ = routes._trajectory(gram, distance, scores, k=k, beta=beta)
                    np.testing.assert_array_equal(order, legacy_order.numpy())
                    np.testing.assert_array_equal(pivots, legacy_trace["pivots"].numpy())
        np.testing.assert_array_equal(old["D"], np.arange(64))

    def test_e005_ties_and_mmr_equivalence(self):
        gram = np.ones((16, 16), dtype=F32)
        anomaly = np.full(16, 0.25, dtype=F32)
        old = routes.select_e005(sim=gram, a0=anomaly, k=9)
        for method in ("ST", "AN", "V"):
            np.testing.assert_array_equal(old[method], np.arange(9))
        np.testing.assert_array_equal(old["DY"], [0, 2, 8, 10, 1, 3, 4, 5, 6])
        audit = routes.check_mmr_equivalence(sim=gram, a0=anomaly, k=9)
        self.assertEqual(audit["steps_checked"], 8)
        self.assertEqual(audit["mmr_fp32_tie_steps"], 8)
        self.assertEqual(audit["scaled_fp64_tie_steps"], 8)
        self.assertEqual(audit["mismatches"], [])
        random = _full_inputs()
        audit = routes.check_mmr_equivalence(sim=random["sim"], a0=random["a0"])
        self.assertEqual(audit["steps_checked"], 191)
        json.dumps(audit, allow_nan=False)

    def test_mmr_rewrite_reports_rounding_and_keeps_original_tie_break(self):
        gram = np.eye(4, dtype=F32)
        gram[0, 2] = gram[2, 0] = F32(0.2)
        a0 = np.array([1, 0.25, 0.3, 0], dtype=F32)
        result = routes.check_mmr_equivalence(sim=gram, a0=a0, k=3)
        self.assertEqual(result["st_fp32_tie_steps"], 1)
        self.assertEqual(result["mmr_fp32_tie_steps"], 1)
        self.assertEqual(result["scaled_fp64_tie_steps"], 0)
        self.assertEqual(len(result["mismatches"]), 1)
        mismatch = result["mismatches"][0]
        self.assertEqual((mismatch["st"], mismatch["mmr_fp32"], mismatch["mmr_scaled_fp64"]), (1, 1, 2))
        self.assertGreater(mismatch["scaled_fp64_gap"], 0)


class MethodTests(unittest.TestCase):
    def test_rank_scaling_average_ties_and_endpoints(self):
        raw = np.array([0.5, 0.5, 0.25, 1], dtype=F32)
        np.testing.assert_array_equal(routes._ranks_twice(raw), [3, 3, 0, 6])
        np.testing.assert_array_equal(routes._percentile(raw), [0.5, 0.5, 0, 1])
        ref = np.array([0.1, 0.3, 0.4, 0.2], dtype=F32)
        ordered = np.sort(ref)
        mapped, fallback = routes._rank_scale(raw, ordered, ref)
        np.testing.assert_array_equal(mapped, ordered[[1, 2, 0, 3]])
        self.assertEqual(fallback, 0)
        same, fallback = routes._rank_scale(ref, ordered, ref)
        np.testing.assert_array_equal(same, ref)
        self.assertEqual(fallback, 0)
        same, fallback = routes._rank_scale(np.zeros_like(ref), ordered, ref)
        np.testing.assert_array_equal(same, ref)
        self.assertEqual(fallback, 1)
        self.assertIs(routes._a3_raw(ref, raw, 0), ref)
        self.assertIs(routes._a3_raw(ref, raw, 1), raw)
        k1, key = routes._a_family_raw("A1", 1, a0=ref, nearest=ref[:, None], layer={}, a4={}, a5={})
        self.assertEqual(key, "a1_k1")
        np.testing.assert_array_equal(routes._rank_scale(k1, ordered, ref)[0], ref)
        np.testing.assert_array_equal(routes._rank_mix(ref, -ref, 0.5), np.full(4, 0.5, dtype=F32))

    def test_d1_d2_match_independent_greedy_reference(self):
        rng = np.random.default_rng(3)
        sim = rng.uniform(-0.8, 0.95, size=(25, 25)).astype(F32)
        sim = np.triu(sim) + np.triu(sim, 1).T
        np.fill_diagonal(sim, 1)
        anomaly = (rng.integers(0, 11, size=25) / 10).astype(F32)
        weight = F32(1) + F32(1.5) * (routes._percentile(anomaly) - F32(0.5))
        for residual, factor in (
            (np.roll(np.roll(sim, 3, axis=0), 3, axis=1), None),
            (np.ones_like(sim), None),
            (None, weight),
            (None, np.ones_like(anomaly)),
        ):
            expected = _reference(sim, anomaly, 17, residual=residual, weight=factor)
            actual = routes._trajectory(
                sim, F32(1) - sim, anomaly, k=17,
                residual=F32(1) - residual if residual is not None else None, diversity_weight=factor,
            )
            for result, reference in zip(actual[:3], expected[:3]):
                np.testing.assert_array_equal(result, reference)
            if residual is not None and (residual == 1).all():
                self.assertEqual(actual[2], 17)
            if factor is not None and (factor == 1).all():
                np.testing.assert_array_equal(
                    actual[0], routes.select_e005(sim=sim, a0=anomaly, methods="ST", k=17)["ST"],
                )

    def test_d1_residual_fallback_and_unrenormalized_mean(self):
        unit = torch.zeros(routes.CELLS, 3)
        unit[:, 0] = 1.0
        unit[1] = torch.tensor([0.0, 1.0, 0.0])
        bank = torch.zeros(20, 3)
        bank[:, 0] = 1.0
        bank[1] = torch.tensor([0.0, 0.0, 1.0])
        bank[2] = torch.tensor([0.0, 1.0, 0.0])
        indices = torch.arange(20).repeat(routes.CELLS, 1)
        one, three = routes._d1_distances(unit, bank, indices, {1, 3}).values()
        self.assertEqual(one[1], routes.CELLS - 1)
        self.assertEqual(three[1], 0)
        swapped = indices.clone()
        swapped[:, :2] = indices[:, [1, 0]]
        with self.assertRaisesRegex(ValueError, "original bank row order"):
            routes._d1_distances(unit, bank, swapped, {1}, np.zeros((routes.CELLS, 20), dtype=F32))
        original_mean = bank[:3].mean(dim=0)
        direction = F.normalize(unit - original_mean, dim=1, eps=1e-8)
        torch.testing.assert_close(torch.from_numpy(three[0]), 1.0 - direction @ direction.T)

    def test_d3_pool_and_quota_prefixes(self):
        rng = np.random.default_rng(98)
        sim = rng.uniform(0.1, 0.7, size=(36, 36)).astype(F32)
        a0 = rng.uniform(0.0, 1.0, size=36).astype(F32)
        high = np.sort(routes._stable_top(a0, 12))
        low = np.setdiff1d(np.arange(len(a0)), high)
        high_order = routes._trajectory(sim, F32(1) - sim, a0, k=12, candidates=high)[0]
        low_order = routes._trajectory(sim, F32(1) - sim, a0, k=12, candidates=low)[0]
        np.testing.assert_array_equal(high_order, _reference(sim, a0, 12, candidates=high)[0])
        np.testing.assert_array_equal(low_order, _reference(sim, a0, 12, candidates=low)[0])
        for q in (0, 2, 4, 7, 12):
            order = routes._interleave(high_order, low_order, q, 12)
            np.testing.assert_array_equal(np.cumsum(np.isin(order, high)), np.arange(1, 13) * q // 12)
        np.testing.assert_array_equal(np.sort(routes._interleave(high_order, low_order, 12, 12)), high)

    def test_beta_schedules_and_local_boundary_accounting(self):
        for size in (0.2, 0.5, 1):
            beta = routes._progress("linear_max", size, 192)
            self.assertEqual(beta[0], F32(0))
            self.assertEqual(beta[-1], F32(size))
            self.assertTrue(np.all(np.diff(beta) > 0))
            self.assertAlmostEqual(float(beta.mean()), size / 2, places=7)
        for power in (0.5, 2):
            beta = routes._progress("power_mean025", power, 192)
            self.assertEqual(beta[0], F32(0))
            self.assertLessEqual(beta.max(), F32(1))
            self.assertTrue(np.all(np.diff(beta) > 0))
            self.assertAlmostEqual(float(beta.mean()), 0.25, places=7)
        sim = np.full((25, 25), 0.8, dtype=F32)
        np.fill_diagonal(sim, 1)
        anomaly = np.ones(25, dtype=F32)
        anomaly[[6, 12, 14, 24]] = [0.125, 0.0, 0.5, 0.125]
        high = np.ones(25, dtype=np.uint8)
        high[[0, 13, 14]] = 0
        for m in (2, 3, 4, 6, 8):
            with self.subTest(local=m):
                reference = _reference(sim, anomaly, 25, high=high, limit=m)
                actual = routes._trajectory(
                    sim, F32(1) - sim, anomaly, k=25, high=high, local_count=m, penalty=True,
                )
                for result, expected in zip(actual, reference):
                    np.testing.assert_array_equal(result, expected)
                trace = routes._penalty_summary(actual[3])["candidates"]
                if m > 3:
                    self.assertEqual(trace["corner"]["beta_at_one_count"], 0)
                if m > 5:
                    self.assertEqual(trace["edge"]["beta_at_one_count"], 0)
                self.assertGreater(trace["interior"]["deduction_sum"], 0)
        for progress in (np.zeros(25, dtype=F32), np.ones(25, dtype=F32), routes._progress("linear_max", 0.5, 25)):
            actual = routes._trajectory(sim, F32(1) - sim, anomaly, k=25, beta=progress, penalty=True)
            expected = _reference(sim, anomaly, 25, beta=progress)
            for result, reference in zip(actual, expected):
                np.testing.assert_array_equal(result, reference)

    def test_adore_rescores_trimmed_rows_and_records_near_zero_center(self):
        features = torch.zeros(10, 2)
        features[:, 0] = 1
        features[:2, 0] = -1
        scores, trace = routes._trimmed_scores(features)
        np.testing.assert_array_equal(routes._stable_top(scores, 2), [0, 1])
        self.assertEqual(trace["trimmed_count"], 2)
        self.assertEqual(trace["tied_rate"], 1.0)
        features[:5, 0] = -1
        _, trace = routes._trimmed_scores(features)
        self.assertTrue(trace["near_zero_initial_center"])
        self.assertFalse(trace["near_zero_trimmed_center"])
        patches = torch.zeros(routes.CELLS, 4, 3)
        patches[:, :, 1] = 3.0
        patches[:, 0, 1] = -4.0
        middle = routes._adore_middle(patches)
        torch.testing.assert_close(middle, F.normalize(patches[:, 1], dim=1))

    def test_keep_grid_has_raster_ties_and_phase_boundaries(self):
        scores = np.zeros(16, dtype=F32)
        np.testing.assert_array_equal(routes._keep_grid_order(scores, 4, 6), [0, 2, 8, 10, 1, 3])
        scores[15] = 2
        np.testing.assert_array_equal(routes._keep_grid_order(scores, 4, 6), [15, 0, 2, 8, 1, 3])


class IntegrationTests(unittest.TestCase):
    def test_all_54_ids_and_source_vectors(self):
        torch.set_num_threads(1)
        inputs = _full_inputs()
        result = routes.select_routes(**inputs)
        self.assertEqual(list(result.orders), list(routes._matrix()))
        self.assertEqual(len(result.orders), 54)
        self.assertEqual(set(result.orders), set(result.anomaly_keys))
        self.assertEqual(set(result.orders), set(result.diagnostics))
        self.assertEqual(set(result.anomaly_keys.values()), set(result.anomalies))
        json.dumps(result.diagnostics, allow_nan=False)
        for arm, order in result.orders.items():
            with self.subTest(arm=arm):
                self.assertEqual(order.dtype, np.int64)
                self.assertEqual(len(order), 192)
                self.assertEqual(len(np.unique(order)), 192)
                self.assertGreaterEqual(order.min(), 0)
                self.assertLess(order.max(), 576)
                raw = result.anomalies[result.anomaly_keys[arm]]
                self.assertEqual(raw.dtype, F32)
                self.assertEqual(raw.shape, (576,))
                self.assertTrue(np.isfinite(raw).all())
        self.assertEqual(result.anomaly_keys["AN16"], result.anomaly_keys["A2_block_16"])
        np.testing.assert_array_equal(
            result.anomalies[result.anomaly_keys["AN16"]], inputs["layer_anomaly"][16].numpy(),
        )
        np.testing.assert_array_equal(result.orders["SETS_VLM"], np.arange(192))
        ref = inputs["reference16"].numpy()
        expected_ap = inputs["layer_anomaly"][16].numpy() * (F32(0.5) + F32(0.5) * ref)
        np.testing.assert_array_equal(result.anomalies["ap192"], expected_ap)
        np.testing.assert_array_equal(result.anomalies["a1_k3"], inputs["nn_distances"][:, :3].numpy().mean(axis=1))
        self.assertEqual(result.orders["MMR_A_FIRST"][0], inputs["a0"].argmax())
        self.assertEqual(result.orders["MMR_A_NORM"][0], inputs["a0"].argmax())
        for arm in ("B1", "B4", "B6"):
            actual = result.diagnostics[arm]["penalty"]
            self.assertEqual(sum(region["count"] for region in actual["selected"].values()), 192)
            self.assertEqual(sum(region["count"] for region in actual["candidates"].values()), sum(range(385, 577)))
        subset = routes.select_routes(
            sim=inputs["sim"], a0=inputs["a0"], config_ids=("KEEP_GRID", "B6", "MMR_A_NORM"),
        )
        for arm, order in subset.orders.items():
            np.testing.assert_array_equal(order, result.orders[arm])
            self.assertEqual(subset.diagnostics[arm], result.diagnostics[arm])

    def test_mmr_constant_range_and_sets_cell_perturbation(self):
        sim = torch.ones(routes.CELLS, routes.CELLS)
        anomaly = torch.ones(routes.CELLS)
        query = torch.zeros(routes.CELLS, 5, dtype=torch.bfloat16)
        reference = query.clone()
        query[31, 3] = 0.5
        result = routes.select_routes(
            sim=sim, a0=anomaly, merger=query, first_merger=reference,
            config_ids=("MMR_A_FIRST", "MMR_A_NORM", "SETS_VLM"),
        )
        for arm in ("MMR_A_FIRST", "MMR_A_NORM"):
            np.testing.assert_array_equal(result.orders[arm], np.arange(192))
        self.assertEqual(result.diagnostics["MMR_A_NORM"]["constant_range_fallback"], 1)
        self.assertEqual(result.diagnostics["MMR_A_NORM"]["vs_first"], {"overlap": 192, "first_divergence_step": None})
        self.assertEqual(result.orders["SETS_VLM"][0], 31)
        self.assertEqual(result.anomalies["sets_vlm"][31], 0.5)


if __name__ == "__main__":
    unittest.main()
