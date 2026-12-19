"""The greedy selector and its C++ kernel on rectangular grids: the pick orders must equal a
NumPy reference that states the E006 rules once more, and a position or count defined on the
192-pick budget must round the same way wherever it is carried to another budget.

    cd <experiment directory> && PYTHONPATH=. python -m unittest discover -s tests
"""
from __future__ import annotations

import math
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from e007 import replay, select, signals
from e007.common import ENDPOINTS
from e007.data import budget

F32 = np.float32


def setUpModule():
    global WORK
    WORK = tempfile.mkdtemp(prefix="e007-test-")
    select.R = Path(WORK)  # build the kernel outside the run tree


def tearDownModule():
    shutil.rmtree(WORK, ignore_errors=True)


def reference(height, width, distance, gram, anomaly, k, lam, beta, coverage, residual_sim, residual):
    """First-diversity, optional rank-by-rank maps, clipped 3x3 coverage, strict > with the
    first still-active cell winning a tie. ``residual``: the diversity uses the D1 residual
    Gram matrix; ``coverage``: the coverage uses it too."""
    n = height * width
    residual_distance = F32(1) - np.asarray(residual_sim, dtype=F32)

    def first_div(matrix):
        out = np.full(n, np.inf, dtype=F32)
        for j in range(n):
            row = matrix[j].copy()
            row[j] = np.inf
            out = np.minimum(out, row)
        return out

    def scaled(indices, original, prototype):
        if not indices or all(prototype[i] == prototype[indices[0]] for i in indices):
            return None
        old = sorted(indices, key=lambda i: (original[i], i))
        new = sorted(indices, key=lambda i: (prototype[i], i))
        out = np.zeros(n, dtype=F32)
        for o, w in zip(old, new):
            out[w] = original[o]
        return out

    active = list(range(n))
    base = first_div(distance)
    adjusted = first_div(residual_distance) if residual else None
    base_cover, raw_cover = np.zeros(n, dtype=F32), np.zeros(n, dtype=F32)
    order = []
    for t in range(k):
        diversity, cover = base, base_cover
        if residual:
            mapped = scaled(active, base, adjusted)
            diversity = base if mapped is None else mapped
        if coverage:
            mapped = scaled([i for i in active if base_cover[i] > 0], base_cover, raw_cover)
            cover = base_cover if mapped is None else mapped
        coefficient = F32(0) if beta is None else F32(beta[t])
        rest = np.array(active)
        priority = diversity[rest] + F32(lam) * np.maximum(F32(0), anomaly[rest] - coefficient * cover[rest])
        chosen = active[int(np.flatnonzero(priority == priority.max())[0])]
        order.append(chosen)
        active.remove(chosen)
        if t + 1 == k:
            break
        row = distance[chosen]
        base[active] = row[active] if t == 0 else np.minimum(base[active], row[active])
        if residual:
            row = residual_distance[chosen]
            adjusted[active] = row[active] if t == 0 else np.minimum(adjusted[active], row[active])
        y, x = divmod(chosen, width)
        for ny in range(max(0, y - 1), min(height - 1, y + 1) + 1):
            for nx in range(max(0, x - 1), min(width - 1, x + 1) + 1):
                nb = ny * width + nx
                if nb != chosen:
                    contribution = max(F32(0), gram[chosen, nb]) * anomaly[chosen]
                    base_cover[nb] = max(base_cover[nb], contribution)
                    if coverage:
                        raw = contribution * max(F32(0), residual_sim[chosen, nb])
                        raw_cover[nb] = max(raw_cover[nb], raw)
    return np.array(order, dtype=np.int64)


def inputs(rng, height, width, dim=24, flat=False):
    def unit(rows):
        v = rng.normal(size=(rows, dim)).astype(F32)
        return v / np.linalg.norm(v, axis=1, keepdims=True).astype(F32)
    n = height * width
    vectors, residual = unit(n), unit(n)
    gram = vectors @ vectors.T
    anomaly = rng.uniform(0.0, 0.6, size=n).astype(F32)
    if flat:  # one long tie in the distances and in the anomaly
        gram = np.full((n, n), 0.1, dtype=F32)
        np.fill_diagonal(gram, 1.0)
        anomaly = np.full(n, 0.3, dtype=F32)
    return gram, select.image_scores(gram, anomaly), residual @ residual.T


PLANS = {
    "X_RO_2_LR": dict(lam=2.0, beta="linear", coverage=True, residual=True),
    "X_RO_2_FO": dict(lam=2.0, beta=0.1, coverage=False, residual=True),
    "X_OO_8_FR": dict(lam=8.0, beta=0.1, coverage=True, residual=False),
    "X_OO_8_FO": dict(lam=8.0, beta=0.1, coverage=False, residual=False),
    "ST": dict(lam=4.0, beta=None, coverage=False, residual=False),
}


class Select(unittest.TestCase):
    def check(self, height, width, k, seed, flat=False):
        rng = np.random.default_rng(seed)
        gram, (_, distance, anomaly), residual_sim = inputs(rng, height, width, flat=flat)
        layer16 = rng.normal(size=height * width).astype(F32)
        reference16 = rng.uniform(0.2, 1.0, size=height * width).astype(F32)
        a5 = {w: (anomaly * rng.uniform(0.5, 2.0, size=height * width)).astype(F32) for w in (3, 5)}
        out, _ = select.select_all(gram, distance, anomaly, residual_sim, layer16, reference16, a5, (height, width), k)
        self.assertEqual(tuple(out), ENDPOINTS)

        def run(name, scores):
            plan = dict(PLANS[name])
            plan["beta"] = select.linear_beta(k) if plan["beta"] == "linear" else (
                None if plan["beta"] is None else np.full(k, F32(plan["beta"])))
            return reference(height, width, distance, gram, scores, k, residual_sim=residual_sim, **plan)

        for name in PLANS:
            self.assertEqual(out[name].tolist(), run(name, anomaly).tolist(), name)
        original_sorted = np.sort(anomaly, kind="stable")
        for name, side in (("A5_side_3", 3), ("A5_side_5", 5)):
            scaled, fallback = select.rank_scale(a5[side], original_sorted, anomaly)
            self.assertEqual(out[name].tolist(), run("ST", scaled).tolist(), name)
            self.assertEqual(fallback, 0)
        top = np.argsort(-(layer16 * (F32(0.5) + F32(0.5) * reference16)), kind="stable")[:k]
        self.assertEqual(out["AP192"].tolist(), top.tolist())
        self.assertEqual(out["AN"].tolist(), np.argsort(-anomaly, kind="stable")[:k].tolist())
        for name in ENDPOINTS:
            order = out[name]
            self.assertEqual(len(np.unique(order)), k, name)
            self.assertGreaterEqual(int(order.min()), 0)
            self.assertLess(int(order.max()), height * width)

    def test_orders_equal_the_reference_on_rectangular_grids(self):
        for height, width, k in ((5, 7, 11), (6, 6, 12), (9, 4, 12), (24, 24, 192), (13, 29, 125)):
            for seed in range(3):
                self.check(height, width, k, seed)

    def test_ties_pick_the_first_active_cell(self):
        self.check(6, 7, 14, 0, flat=True)

    def test_the_budget_must_fit_the_grid_and_rank_coverage_needs_the_residual(self):
        gram, (_, distance, anomaly), residual = inputs(np.random.default_rng(1), 4, 5)
        with self.assertRaises(AssertionError):
            select.trajectory(4, 5, distance, gram, anomaly, k=21, lam=4.0)
        with self.assertRaises(AssertionError):
            select.trajectory(4, 5, distance, gram, anomaly, k=4, lam=2.0, coverage=select.RANK)

    def test_divergence_counts_swaps_in_every_prefix(self):
        rng = np.random.default_rng(3)
        for _ in range(50):
            k = int(rng.integers(1, 40))
            fr, fo = rng.permutation(80)[:k], rng.permutation(80)[:k]
            want = [j + 1 - len(set(fr[:j + 1]) & set(fo[:j + 1])) for j in range(k)]
            self.assertEqual(select.divergence(fr, fo).tolist(), want)
        same = np.arange(30)
        self.assertEqual(select.divergence(same, same).tolist(), [0] * 30)

    def test_rank_scale_gives_the_original_scale_rank_by_rank(self):
        original = np.array([0.1, 0.5, 0.2, 0.9], dtype=F32)
        raw = np.array([9.0, -1.0, 5.0, 0.0], dtype=F32)
        mapped, fallback = select.rank_scale(raw, np.sort(original, kind="stable"), original)
        self.assertEqual(mapped.tolist(), original[[3, 0, 1, 2]].tolist())  # the largest raw gets the largest original
        self.assertEqual(fallback, 0)
        same, fallback = select.rank_scale(np.ones(4, dtype=F32), np.sort(original), original)
        self.assertEqual(same.tolist(), original.tolist())
        self.assertEqual(fallback, 1)

    def test_linear_beta_runs_from_zero_to_the_end(self):
        beta = select.linear_beta(192)
        self.assertEqual((beta[0], beta[-1]), (np.float32(0), np.float32(0.2)))
        self.assertTrue(np.all(np.diff(beta) > 0) and beta.dtype == F32)


class Carrying(unittest.TestCase):
    def test_the_budget_rule_is_round_half_up_of_one_third(self):
        self.assertEqual([budget(n) for n in (576, 625, 1369, 1872, 1944)], [192, 208, 456, 624, 648])
        for n in range(3, 2000):
            self.assertEqual(budget(n), math.floor(n / 3 + 0.5))
            self.assertEqual(budget(n), signals.round_ratio(1, 3, n))

    def test_positions_and_counts_scale_with_the_budget(self):
        for keep in range(192, 700):
            for value in (4, 41, 178, 180):
                self.assertEqual(replay.carried(value, keep, "scaled"), max(1, (value * keep + 96) // 192))
                self.assertEqual(replay.carried(value, keep, "plain"), min(value, keep))
        self.assertEqual(replay.carried(41, 192, "scaled"), 41)
        self.assertEqual((replay.carried(178, 624, "scaled"), replay.carried(4, 624, "scaled")), (579, 13))
        self.assertEqual(replay.carried(180, 625, "scaled"), 586)

    def test_concentration_and_peaks_at_576_cells_are_the_e006_numbers(self):
        self.assertEqual(signals.concentration_pair(576, False), (48, 192))
        self.assertEqual(signals.concentration_pair(576, True), (48, 192))
        self.assertEqual(signals.peak_scales(576, True), (1, 2, 3))
        self.assertEqual(signals.peak_scales(576, False), (1, 2, 3))
        self.assertEqual(signals.concentration_pair(1944, False), (162, 648))
        self.assertEqual(signals.peak_scales(1944, True), (3, 7, 10))


if __name__ == "__main__":
    unittest.main()
