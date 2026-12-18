import json
import unittest

import numpy as np
import torch
from torch.nn import functional as F

import cross_routes as cross
import routes


F32 = np.float32


def _spec(d="base", a="base", lam=4.0, b="off", strength=0.0, c="base"):
    return dict(d=d, a=a, lam=lam, b=b, strength=strength, c=c)


def _fixture():
    rng = torch.Generator().manual_seed(44)
    n = routes.CELLS
    query = F.normalize(torch.randn(n, 17, generator=rng), dim=1)
    bank = F.normalize(torch.randn(193, 17, generator=rng), dim=1)
    nearest = 1.0 - (query @ bank.T).clamp(-1, 1)
    indices = nearest.argsort(dim=1, stable=True)[:, :20].contiguous()
    return dict(
        x=query, bank=bank, indices=indices, a0=nearest.gather(1, indices[:, :1])[:, 0],
        sim=query @ query.T, a16=torch.randint(0, 64, (n,), generator=rng).float() / 64,
        ref16=torch.rand(n, generator=rng) * 2 - 1, a24=torch.rand(n, generator=rng),
    )


def _remap(ids, base, raw, keep):
    """Use independently sorted scalar lists for the prescribed rank assignment."""
    values = [raw[pos] for pos in keep]
    if not values or min(values) == max(values):
        return base, 1
    result = np.zeros_like(base)
    original = sorted(base[pos] for pos in keep)
    for pos, value in zip(sorted(keep, key=lambda p: (raw[p], ids[p])), original):
        result[pos] = value
    return result, 0


def _reference(gram, a0, a, residual, beta, lam, coverage, d, k):
    n = len(a0)
    side = int(n ** 0.5)
    distance = F32(1) - gram
    residual_distance = F32(1) - residual
    first = distance.copy()
    first_resid = residual_distance.copy()
    np.fill_diagonal(first, np.inf)
    np.fill_diagonal(first_resid, np.inf)
    chosen = []
    active = list(range(n))
    stats = dict(d_fallback=0, c_fallback=0, sum_min=0.0, sum_c=0.0, sum_c0=0.0,
                 sum_candidates_c=0.0, sum_candidates_c0=0.0, max_step_candidate_mass_error=0.0)
    weight = F32(1) + F32(1.5) * (routes._percentile(a0) - F32(0.5))
    for t in range(k):
        if chosen:
            base = distance[np.ix_(chosen, active)].min(axis=0)
            raw_d = residual_distance[np.ix_(chosen, active)].min(axis=0)
        else:
            base = first[:, active].min(axis=0)
            raw_d = first_resid[:, active].min(axis=0)
        if d == "weighted":
            raw_d = base * weight[active]
        if d != "base":
            base, fallback = _remap(active, base, raw_d, list(range(len(active))))
            stats["d_fallback"] += fallback
        c0 = np.zeros(len(active), dtype=F32)
        raw = np.zeros_like(c0)
        for pos, i in enumerate(active):
            iy, ix = divmod(i, side)
            for j in chosen:
                jy, jx = divmod(j, side)
                if max(abs(iy - jy), abs(ix - jx)) <= 1:
                    value = max(F32(0), gram[j, i]) * a0[j]
                    c0[pos] = max(c0[pos], value)
                    raw[pos] = max(raw[pos], value * max(F32(0), residual[j, i]))
        cover = raw if coverage == "raw" else c0
        if coverage == "rank":
            cover, fallback = _remap(active, c0, raw, np.flatnonzero(c0 > 0).tolist())
            stats["c_fallback"] += fallback
        penalty = beta[t] * cover
        scores = base + F32(lam) * np.maximum(F32(0), a[active] - penalty)
        winner = int(np.argmax(scores))
        stats["sum_min"] += float(min(a[active[winner]], penalty[winner]))
        stats["sum_c"] += float(cover[winner])
        stats["sum_c0"] += float(c0[winner])
        total, total0 = sum(map(float, cover)), sum(map(float, c0))
        stats["sum_candidates_c"] += total
        stats["sum_candidates_c0"] += total0
        stats["max_step_candidate_mass_error"] = max(stats["max_step_candidate_mass_error"], abs(total - total0))
        chosen.append(active.pop(winner))
    return np.array(chosen, dtype=np.int64), stats


class CrossTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.inputs = _fixture()

    def test_old_endpoints_and_five_double_pass_arms(self):
        args = self.inputs
        specs = {
            "ST": _spec(), "DY": _spec(b="fixed", strength=1), "V": _spec(lam=0),
            "D1_neighbors_10": _spec(d="res"), "D2_slope_1p5": _spec(d="weighted"),
            "A3_mid_weight_0p75": _spec(a="fusion"),
            "B_progress_linear_max_0p2": _spec(b="linear", strength=0.2),
            "A2_block_16": _spec(a="mid"), "A2_block_24": _spec(a="late"),
            "B1": _spec(b="fixed", strength=0.1),
        }
        old = routes.select_e005(sim=args["sim"], a0=args["a0"], methods=("ST", "DY", "V"))
        new = routes.select_routes(
            sim=args["sim"], a0=args["a0"], unit_merger=args["x"], unit_bank=args["bank"],
            nn_indices=args["indices"], layer_anomaly={16: args["a16"], 24: args["a24"]},
            config_ids=(*tuple(specs)[3:], "D1_neighbors_5"),
        )
        orders, traces = cross.select(**args, specs=specs)
        self.assertEqual(list(orders), list(specs))
        self.assertEqual(list(traces), list(specs))
        json.dumps(traces, allow_nan=False)
        expected = {**old, **new.orders}
        for arm, order in orders.items():
            with self.subTest(arm=arm):
                np.testing.assert_array_equal(order, expected[arm])
        self.assertEqual(traces["ST"]["sum_min"], 0)
        self.assertGreater(traces["DY"]["sum_min"], 0)

        # The public crossed factor uses k=10. Run its native endpoint with k=5
        # as a separate regression of the other double-pass D1 route.
        gram, distance, a0 = routes._image_scores(args["sim"], args["a0"])
        d1_k5 = routes._d1_distances(args["x"], args["bank"], args["indices"], {5})[5][0]
        order, _ = cross._trajectory(gram, distance, a0, a0, lam=4, residual_distance=d1_k5)
        np.testing.assert_array_equal(order, expected["D1_neighbors_5"])

    def test_independent_prefix_reference_and_mass_conservation(self):
        rng = np.random.default_rng(273)
        gram = rng.integers(-1, 8, (25, 25)).astype(F32) / F32(8)
        residual = rng.integers(-2, 8, (25, 25)).astype(F32) / F32(8)
        a0 = rng.integers(0, 12, 25).astype(F32) / F32(8)
        a = np.roll(a0, 6)
        beta = routes._progress("linear_max", 0.65, 22)
        self.assertFalse(np.array_equal(gram, gram.T))
        for c, d in (("base", "base"), ("raw", "res"), ("rank", "weighted"), ("rank", "res")):
            with self.subTest(c=c, d=d):
                got, metrics = cross._trajectory(
                    gram, F32(1) - gram, a0, a, k=22, lam=2.5, beta=beta, c=c, residual_sim=residual,
                    residual_distance=F32(1) - residual if d == "res" else None,
                    diversity_weight=F32(1) + F32(1.5) * (routes._percentile(a0) - F32(0.5))
                    if d == "weighted" else None,
                )
                expected, expected_metrics = _reference(gram, a0, a, residual, beta, 2.5, c, d, 22)
                np.testing.assert_array_equal(got, expected)
                self.assertEqual(metrics, expected_metrics)
                if c == "rank":
                    self.assertEqual(metrics["sum_candidates_c"], metrics["sum_candidates_c0"])
                    self.assertEqual(metrics["max_step_candidate_mass_error"], 0)
                    self.assertGreater(metrics["c_fallback"], 0)

    def test_ap_and_norm_use_rank_scaled_anomaly(self):
        args = self.inputs
        gram, distance, a0 = routes._image_scores(args["sim"], args["a0"])
        ap = (args["a16"] * (0.5 + 0.5 * args["ref16"])).numpy()
        mean = torch.zeros_like(args["x"])
        for rank in range(10):
            mean = mean + args["bank"][args["indices"][:, rank]]
        norm = (args["x"] - mean / 10).norm(dim=1).numpy()
        checks = {"ap": ap, "norm": norm}
        orders, _ = cross.select(**args, specs={arm: _spec(a=arm) for arm in checks})
        for arm, raw in checks.items():
            mapped = routes._rank_scale(raw, np.sort(a0, kind="stable"), a0)[0]
            order = routes._trajectory(gram, distance, mapped, k=192)[0]
            np.testing.assert_array_equal(orders[arm], order)

    def test_empty_and_tied_maps_and_invalid_factors(self):
        n = routes.CELLS
        x = torch.ones(n, 1)
        bank = torch.ones(20, 1)
        sim = torch.ones(n, n)
        raw = torch.full((n,), 0.5)
        args = dict(x=x, bank=bank, indices=torch.arange(20).repeat(n, 1), a0=raw, sim=sim,
                    a16=raw, ref16=raw, a24=raw)
        _, traces = cross.select(
            **args, specs={"flat": _spec(d="res", a="norm", b="fixed", strength=0.25, c="rank")},
        )
        self.assertEqual(traces["flat"]["d_fallback"], 192)
        self.assertEqual(traces["flat"]["a_fallback"], 1)
        self.assertEqual(traces["flat"]["c_fallback"], 192)
        self.assertEqual(traces["flat"]["small_residual_fallback_cells"], 576)
        with self.assertRaisesRegex(ValueError, "invalid d level"):
            cross.select(**args, specs={"bad": _spec(d="unregistered")})


if __name__ == "__main__":
    unittest.main()
