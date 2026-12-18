"""CPU checks for the E006 weighted spatial coverage selector."""

import hashlib
import math
import os
import sys
import time
import unittest

import numpy as np

from extension.challengers.dpp_routes import BUDGET, CELLS, _cosine_gram
from extension.challengers.test_dpp_routes import full_case
from extension.spatial_coverage.cover import SIDE, _solve, prepare, select


TRACE_COLUMNS = ("D", "A", "C", "adjusted_A", "score", "weighted_coverage")


def reference_kernel(raw, v):
    raw = raw.astype(np.float64)
    diagonal = np.sqrt(raw.diagonal())
    cosine = (raw + raw.T) / (2.0 * np.outer(diagonal, diagonal))
    np.fill_diagonal(cosine, 1.0)
    np.maximum(cosine, 0.0, out=cosine)
    if math.isinf(v):
        return cosine
    rows, cols = np.indices((SIDE, SIDE)).reshape(2, CELLS)
    distance = np.subtract.outer(rows, rows) ** 2 + np.subtract.outer(cols, cols) ** 2
    with np.errstate(over="ignore", under="ignore"):
        return cosine * np.exp(-distance / (2.0 * v))


def oracle(kernel, weights, anomaly, *, lam, beta, local, budget):
    """Rebuild every candidate's exact FP64 terms from the entire prefix."""
    n = len(weights)
    side = math.isqrt(n)
    rows, cols = np.divmod(np.arange(n), side)
    nearby = (np.abs(rows[:, None] - rows) <= 1) & (np.abs(cols[:, None] - cols) <= 1)
    lam = np.broadcast_to(lam, (budget,))
    beta = np.broadcast_to(beta, (budget,))
    remaining = np.arange(n)
    chosen = []
    trace = []
    with np.errstate(over="ignore", under="ignore"):
        for step in range(budget):
            coverage = kernel[:, chosen].max(axis=1, initial=0.0)
            covered_anomaly = kernel[np.ix_(remaining, chosen)] * anomaly[chosen]
            if local:
                covered_anomaly = np.where(nearby[np.ix_(remaining, chosen)], covered_anomaly, 0.0)
            suppression = covered_anomaly.max(axis=1, initial=0.0)
            residual = anomaly[remaining] if beta[step] == 0 else np.maximum(
                anomaly[remaining] - beta[step] * suppression, 0.0)
            by_demand = np.maximum(kernel[:, remaining].T - coverage, 0.0) * weights
            gain = np.add.accumulate(by_demand, axis=1)[:, -1]
            scores = gain + lam[step] * residual if lam[step] else gain
            best = np.argmax(scores)
            row = remaining[best]
            chosen.append(row)
            remaining = np.delete(remaining, best)
            coverage = kernel[:, chosen].max(axis=1)
            trace.append((gain[best], anomaly[row], suppression[best], residual[best],
                          scores[best], np.add.accumulate(coverage * weights)[-1]))
    return np.asarray(chosen), dict(zip(TRACE_COLUMNS, np.asarray(trace).T), coverage=coverage)


def assert_identical(order, trace, expected, expected_trace):
    np.testing.assert_array_equal(order, expected)
    for column in (*TRACE_COLUMNS, "coverage"):
        np.testing.assert_array_equal(trace[column], expected_trace[column], err_msg=column)


class CoverTests(unittest.TestCase):
    def assert_small_matches(self, matrix, weights, anomaly, *, lam=0.0, beta=0.0, local=False):
        side = math.isqrt(len(weights))
        budget = len(weights)
        expected, ref = oracle(matrix, weights, anomaly, lam=lam, beta=beta, local=local, budget=budget)
        for dense in (False, True):
            actual, trace = _solve(matrix, side, weights, anomaly, lam, beta, local, budget, dense)
            assert_identical(actual, trace, expected, ref)
            self.assertFalse(trace["dense_fallback"])
            if dense:
                self.assertEqual(trace["marginal_evaluations"], budget * (budget + 1) // 2)
        return expected, ref

    def test_current_schedule_and_weighted_demands(self):
        rng = np.random.default_rng(137)
        rows = rng.random((9, 4))
        rows /= np.linalg.norm(rows, axis=1, keepdims=True)
        matrix = rows @ rows.T
        w = rng.random(9)
        anomaly = rng.random(9)
        lam = np.array([0.0, 5.0, 1.0, 1.0, 7.0, 0.0, 0.0, 3.0, 1.0])
        beta = np.array([0.0, 1.0, 0.1, 0.1, 3.0, 0.5, 0.0, 1.0, 2.0])
        for local in (False, True):
            with self.subTest(local=local):
                self.assert_small_matches(matrix, w, anomaly, lam=lam, beta=beta, local=local)
        different, _ = self.assert_small_matches(matrix, w, anomaly, lam=0.0)
        uniform, _ = self.assert_small_matches(matrix, np.ones(9), anomaly, lam=0.0)
        self.assertFalse(np.array_equal(different, uniform))

    def test_chebyshev_one_and_grid_borders(self):
        kernel = np.ones((9, 9))
        anomaly = np.array([1.0, 0.9, 0.0, 0.0, 0.95, 0.0, 0.0, 0.0, 0.8])
        global_order, global_trace = self.assert_small_matches(
            kernel, np.zeros(9), anomaly, lam=1, beta=1)
        local_order, local_trace = self.assert_small_matches(
            kernel, np.zeros(9), anomaly, lam=1, beta=1, local=True)
        np.testing.assert_array_equal(global_order, np.arange(9))
        np.testing.assert_array_equal(local_order[:4], [0, 8, 1, 2])
        np.testing.assert_array_equal(global_trace["C"][:2], [0, 1])
        np.testing.assert_array_equal(local_trace["C"][:4], [0, 0, 1, 0.9])

    def test_flat_and_adjacent_float64_scores(self):
        weights = np.array([1.0, np.nextafter(1.0, 2.0), 1.0, 1.0])
        order, _ = self.assert_small_matches(np.eye(4), weights, np.zeros(4))
        np.testing.assert_array_equal(order, [1, 0, 2, 3])
        # Two distinct anomalies round the combined score to the same FP64 value.
        order, _ = self.assert_small_matches(np.eye(4), np.full(4, 0.5), weights, lam=0.25)
        np.testing.assert_array_equal(order, np.arange(4))
        # The reference reduction starts at the original row zero, before the unit terms.
        order, trace = self.assert_small_matches(np.ones((4, 4)), np.array([2.**53, 1., 1., 0.]),
                                                  np.zeros(4))
        np.testing.assert_array_equal(order, np.arange(4))
        np.testing.assert_array_equal(trace["D"], [2.**53, 0.0, 0.0, 0.0])

    def test_subnormal_extreme_and_overflow(self):
        sub = np.nextafter(0.0, 1.0)
        order, _ = self.assert_small_matches(np.eye(4), np.array([sub, 2 * sub, 0., 0.]), np.zeros(4))
        np.testing.assert_array_equal(order, [1, 0, 2, 3])
        order, trace = self.assert_small_matches(np.ones((4, 4)), np.zeros(4),
                                                 np.array([1e200, 1e199, 0., 0.]),
                                                 lam=1e100, beta=1e200)
        np.testing.assert_array_equal(order, np.arange(4))
        np.testing.assert_array_equal(trace["adjusted_A"], [1e200, 0., 0., 0.])
        with self.assertRaises(OverflowError):
            _solve(np.eye(4), 2, [1e308, 1e308, 0, 0], np.zeros(4), 0, 0, False, 2, False)
        with self.assertRaises(OverflowError):
            _solve(np.eye(4), 2, np.zeros(4), [1e300, 0, 0, 0], 1e10, 0, False, 1, False)
        raw = np.ones((CELLS, CELLS), dtype=np.float32)
        raw[0, 1] = raw[1, 0] = np.nextafter(np.float32(1.0), np.float32(2.0))
        anomaly = np.zeros(CELLS)
        anomaly[0] = np.finfo(np.float64).max
        with self.assertRaises(OverflowError):
            select(raw, np.zeros(CELLS), anomaly, lam=1, beta=1, budget=2)

    def test_p5_cosine_and_bandwidth(self):
        raw = np.eye(CELLS, dtype=np.float32)
        raw[0, 0] = np.nextafter(np.float32(1.0), np.float32(0.0))
        raw[0, 1], raw[1, 0] = 1 + 2e-7, 1 + 1e-7
        raw[0, 2] = raw[2, 0] = -0.6
        raw[0, 25] = raw[25, 0] = .75
        raw[0, 575] = raw[575, 0] = .75
        geometry = prepare(raw)
        positive = geometry.kernel().matrix
        np.testing.assert_array_equal(positive, np.maximum(_cosine_gram(raw), 0.0))
        self.assertGreater(positive[0, 1], 1.0)
        self.assertEqual(positive[0, 2], 0.0)
        with self.assertRaises(ValueError):
            positive.setflags(write=True)
        for v in (0.2, 1.0, 16.0, np.nextafter(0.0, 1.0), np.finfo(float).max):
            matrix = geometry.kernel(v).matrix
            np.testing.assert_array_equal(matrix, reference_kernel(raw, float(v)))
            np.testing.assert_array_equal(matrix.diagonal(), np.ones(CELLS))
        np.testing.assert_array_equal(geometry.kernel(.75).matrix,
                                      prepare(np.asfortranarray(raw)).kernel(.75).matrix)
        self.assertGreater(geometry.kernel(4).matrix[0, 25], geometry.kernel(4).matrix[0, 575])

    def test_full_size_against_independent_prefix_recomputation(self):
        _, raw, ap = full_case()
        anomaly = ap.astype(np.float64)
        w = np.linspace(.25, 1.25, CELLS)
        geometry = prepare(raw)
        schedules = (
            (np.inf, 0., 0., False),
            (4., .5, .75, True),
            (64., np.linspace(1.0, 0.1, BUDGET), np.linspace(0.0, 1.0, BUDGET), False),
        )
        for v, lam, beta, local in schedules:
            with self.subTest(v=v):
                kernel = geometry.kernel(v)
                order, trace = kernel.select(w, anomaly, lam=lam, beta=beta, local=local)
                expected, ref = oracle(reference_kernel(raw, v), w, anomaly, lam=lam, beta=beta,
                                       local=local, budget=BUDGET)
                assert_identical(order, trace, expected, ref)
                self.assertEqual(order.shape, (BUDGET,))
                self.assertEqual(order.dtype, np.int64)
                self.assertEqual(len(np.unique(order)), BUDGET)
                self.assertTrue(np.all(np.diff(trace["weighted_coverage"]) >= 0.0))
                self.assertLess(trace["marginal_evaluations"], CELLS * BUDGET // 3)
                self.assertFalse(trace["dense_fallback"])

    def test_full_flat_and_input_validation(self):
        raw = np.ones((CELLS, CELLS), dtype=np.float32)
        flat = np.ones(CELLS)
        order, trace = select(raw, flat, flat, lam=1, beta=1)
        np.testing.assert_array_equal(order, np.arange(BUDGET))
        np.testing.assert_array_equal(trace["D"], np.r_[CELLS, np.zeros(BUDGET - 1)])
        np.testing.assert_array_equal(trace["weighted_coverage"], np.full(BUDGET, CELLS))
        order, _ = select(raw, np.zeros(CELLS), np.zeros(CELLS))
        np.testing.assert_array_equal(order, np.arange(BUDGET))
        for bad in (np.ones((3, 3), np.float32), raw.astype(float), raw * 0.5, raw * np.nan):
            with self.assertRaises(ValueError):
                prepare(bad)
        for v in (0, -1, -np.inf, np.nan, complex(1), [4], "4"):
            with self.assertRaises(ValueError):
                prepare(raw).kernel(v)
        kernel = prepare(raw).kernel()
        for w, anomaly, opts in (
            (-flat, flat, {}), (flat, flat * np.inf, {}), (flat[:-1], flat, {}),
            (flat, flat, {"lam": np.ones(BUDGET - 1)}), (flat, flat, {"beta": -1}),
            (flat, flat, {"local": "local"}), (flat, flat, {"budget": 0}),
        ):
            with self.assertRaises(ValueError):
                kernel.select(w, anomaly, **opts)


def check_case(raw, anomaly, v, lam, beta, local):
    w = (1.0 + anomaly.astype(np.float64)) / CELLS
    order, trace = select(raw, w, anomaly, v=v, lam=lam, beta=beta, local=local)
    expected, ref = oracle(reference_kernel(raw, v), w, anomaly, lam=lam, beta=beta,
                           local=local, budget=BUDGET)
    assert_identical(order, trace, expected, ref)
    assert len(np.unique(order)) == BUDGET and not trace["dense_fallback"]
    return hashlib.sha256(order.astype("<i8", copy=False).tobytes()).hexdigest()


def time_sweep(raw, anomaly, profile_size, repeats=10):
    w = (1.0 + anomaly.astype(np.float64)) / CELLS
    flat = np.full(CELLS, 1.0 / CELLS)
    rise = np.linspace(0., 1., BUDGET)
    bandwidths = (.125, 2., 8., 64., np.inf)
    profiles = [
        (w if i % 2 else flat, rise if i % 3 == 0 else i / 10, rise if i % 4 == 0 else 0.5,
         bool(i % 2))
        for i in range(profile_size // len(bandwidths))
    ]
    timings = []
    for attempt in range(repeats + 1):
        start = time.perf_counter()
        geometry = prepare(raw)
        for v in bandwidths:
            kernel = geometry.kernel(v)
            for weights, lam, beta, local in profiles:
                kernel.select(weights, anomaly, lam=lam, beta=beta, local=local)
        if attempt:
            timings.append(1000 * (time.perf_counter() - start))
    print("selection_sweep", profile_size, "ms median/p95/max",
          *np.round(np.quantile(timings, [0.5, 0.95, 1]), 3), flush=True)


def check_sealed_geometry():
    import torch
    from safetensors import safe_open

    from common6 import REV, cohort, digest, load
    from contract6 import (
        LOCK, _inside, _neighbors, bank_source, read_row, unpack, unpack_edges,
    )
    from features6 import normalize, tensor_hash
    from stage6 import read_index

    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    torch.set_num_threads(1)
    seal = load(LOCK)
    stamp = seal["stamp"]
    assert stamp == digest(seal["spec"])
    bank, receipt = bank_source("KSDD2", "surface", stamp)
    meta = load(bank / "bank.json")
    assert meta["revision"] == REV
    print("normal_bank", str(bank), "metadata_sha256", receipt)
    with safe_open(bank / "bank.safetensors", framework="pt", device="cpu") as source:
        vectors = source.get_slice("merger")
        loo = source.get_tensor("loo")
        assert tensor_hash(loo) == meta["tensors"]["loo"]["sha"]
        for i in (0, 1):
            ident = meta["order"][i]
            merger = vectors[i * CELLS:(i + 1) * CELLS]
            assert merger.dtype == torch.bfloat16 and merger.shape == (CELLS, 3584)
            assert tensor_hash(merger) == ident["visual_hash"]
            unit = normalize(merger)
            raw = (unit @ unit.T).numpy()
            anomaly = loo[i].numpy().astype(np.float64)
            print("normal", ident["id"], "visual_sha256", ident["visual_hash"],
                  "cpu_gram_sha256", hashlib.sha256(raw.tobytes()).hexdigest(), flush=True)
            for v, lam, beta, local in (
                (np.inf, 0.3, 0.6, False), (4., np.linspace(0., .75, BUDGET), 0.5, True),
            ):
                print("normal_order", v, check_case(raw, anomaly, v, lam, beta, local), flush=True)
            for count in (20, 50):
                time_sweep(raw, anomaly, count)

    index = read_index("dev", stamp)
    query = cohort("KSDD2", "dev")[1]
    for item in query[:2]:
        record = index[item["id"]]
        parent = read_row(record)
        assert parent["image"] == item["sha256"] and parent["stamp"] == stamp
        anomaly = unpack(parent["signals"]["ap192"]).astype(np.float64)
        near = unpack_edges(parent["neighbor_cosines"])
        raw = np.eye(CELLS, dtype=np.float32)
        sources = np.broadcast_to(np.arange(CELLS)[:, None], _neighbors.shape)
        raw[sources[_inside], _neighbors[_inside]] = near[_inside]
        # At this width exp(-4 / (2v)) rounds to zero. Only the archived 8-neighbors
        # and the nominal 1 diagonals enter the reconstructed kernel.
        v = .002
        print("dev_archived_neighbors", item["id"], "row_sha256", record["sha"],
              "orders", *(check_case(raw, anomaly, v, 0.4, 1e100, local)
                          for local in (False, True)), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--sealed-geometry"]:
        check_sealed_geometry()
    else:
        unittest.main()
