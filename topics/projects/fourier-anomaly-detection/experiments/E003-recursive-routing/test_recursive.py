"""E003 closed-loop risk. Purely synthetic CPU checks."""

from types import SimpleNamespace
import unittest

import numpy as np
import torch

import minimal
import recursive as rec
from frontend import Fields, FULL_GRID
from route_arms import pick as original


def reference(a, distance, loo, k, mode):
    """Direct Python version. Rebuild every prefix and use unscaled integer ranks."""
    order = sorted(range(len(a)), key=lambda i: (-float(a[i]), i))
    reference_rows = np.sort(loo, axis=1)[:, ::-1]
    chosen, log = [order[0]], []

    def rank(values):
        sorted_x = np.sort(values)
        return np.searchsorted(sorted_x, values) + np.searchsorted(sorted_x, values, side="right") - 1

    for t in range(2, k + 1):
        remaining = np.setdiff1d(np.arange(len(a)), chosen)
        j = next(pos for pos, i in enumerate(order, 1) if i not in chosen)
        used = {"recur_j": j, "recur_t": t, "recur_2": 2}[mode]
        refs = reference_rows[:, used - 1]
        target = a[order[used - 1]]
        p = 2 * int(np.sum(refs < target)) + int(np.sum(refs == target))
        d = distance[np.ix_(chosen, remaining)].min(axis=0)
        score = p * rank(a[remaining]) + (2 * len(loo) - p) * rank(d)
        chosen.append(int(remaining[score.argmax()]))
        log.append((j, used, p))
    return np.array(chosen), np.array(log)


class RecursiveTest(unittest.TestCase):
    def check(self, a, distance, loo, k):
        r = minimal.risk(a, np.partition(loo, -2, axis=1)[:, -2])
        ag = minimal.select(a, distance, r, k)
        for arm in rec.arms():
            order, path = rec.select(a, distance, loo, k, arm, trace=True)
            truth, steps = reference(a, distance, loo, k, arm)
            np.testing.assert_array_equal(order, truth)
            np.testing.assert_array_equal(path, steps)
            self.assertEqual(order.dtype, np.int64)
            self.assertEqual(path.dtype, np.int32)
            self.assertEqual(len(set(order)), k)
            np.testing.assert_array_equal(order[:2], ag[:2])
            self.assertEqual(path[0, 2] / (2 * len(loo)), r)
            np.testing.assert_array_equal(rec.select(a, distance, loo, k, arm), order)
            if arm == "recur_2":
                np.testing.assert_array_equal(order, ag)

    def test_brute_small_ties_and_order(self):
        rng = np.random.default_rng(42)
        for n in (2, 3, 5, 9, 16, 43):
            for m in (2, 3, 12):
                a = rng.integers(0, 7, n).astype(np.float32)[::-1] / 5
                d = rng.integers(0, 9, (n, n)).astype(np.float32).T / 5
                loo = rng.integers(0, 7, (m, n)).astype(np.float32) / 5
                self.check(a, d, loo, n)

    def test_highest_rank_can_stall_and_skip(self):
        a = np.array([1, .9, .7, .6, .5], dtype=np.float32)
        d = np.array([[0, .7, 1, .75, .1], [.7, 0, 1, .5, .6], [1, 1, 0, .2, .1],
                      [.75, .5, .2, 0, .8], [.1, .6, .1, .8, 0]], dtype=np.float32)
        loo = np.array([[1, 1, .5, .4, .3], [1, .8, .6, .4, .1]], dtype=np.float32)
        self.check(a, d, loo, 5)
        order, path = rec.select(a, d, loo, 5, trace=True)
        np.testing.assert_array_equal(order[:3], [0, 2, 1])
        np.testing.assert_array_equal(path[:3], [[2, 2, 2], [2, 2, 2], [4, 4, 4]])
        summary = rec.summarize(order, path, 2)
        self.assertEqual(summary["r_changes"], 1)
        self.assertEqual(summary["r_mean"], .75)
        self.assertEqual(summary["j_behind"], 1)
        self.assertEqual(summary["j_distinct"], 3)
        _, control = rec.select(a, d, loo, 5, "recur_t", trace=True)
        np.testing.assert_array_equal(control[1], [2, 3, 4])

    def test_constant_rational_risk(self):
        rng = np.random.default_rng(7)
        a = rng.integers(1, 10, 42).astype(np.float32) / 10
        d = rng.integers(0, 10, (42, 42)).astype(np.float32) / 10
        for p, q in ((0, 3), (1, 3), (1, 2), (5, 12), (3, 3)):
            loo = np.ones((q, len(a)), dtype=np.float32)
            loo[:p] = 0
            expected = minimal.select(a, d, p/q, len(a))
            for mode in rec.arms():
                order, path = rec.select(a, d, loo, len(a), mode, trace=True)
                np.testing.assert_array_equal(order, expected)
                np.testing.assert_array_equal(path[:, 2], 2 * p)

    def test_ties(self):
        a = np.ones(7, dtype=np.float32)
        d = np.zeros((7, 7), dtype=np.float32)
        loo = np.ones((3, 7), dtype=np.float32)
        for mode in rec.arms():
            order, path = rec.select(a, d, loo, 7, mode, trace=True)
            np.testing.assert_array_equal(order, np.arange(7))
            np.testing.assert_array_equal(path[:, 0], np.arange(2, 8))
            np.testing.assert_array_equal(path[:, 2], 3)

    def test_full_grid(self):
        rng = np.random.default_rng(42)
        a = rng.random(576, dtype=np.float32)
        d = rng.random((576, 576), dtype=np.float32)
        loo = rng.random((32, 576), dtype=np.float32)
        self.check(a, d, loo, 192)
        self.check(a.round(2), d.round(2), loo[:12].round(2), 72)
        trajectories = []
        for arm in rec.arms():
            x, px = rec.select(a, d, loo, 192, arm, True)
            y, py = rec.select(a, d, loo, 72, arm, True)
            np.testing.assert_array_equal(x[:72], y)
            np.testing.assert_array_equal(px[:71], py)
            self.assertEqual(rec.summarize(x, px, 32)["prefix_sha"], rec.summarize(y, py, 32)["prefix_sha"])
            trajectories.append(tuple(x))
        self.assertEqual(len(set(trajectories)), 3)

    def test_worker_and_host(self):
        rng = np.random.default_rng(2)
        loo = rng.random((4, 1, 576), dtype=np.float32)
        merger = torch.from_numpy(rng.normal(size=(4 * 576, 8))).to(torch.bfloat16)
        bank = SimpleNamespace(name="synthetic", normal=loo, normal_sha="normal", source_sha="source",
                               n=4, raw={"merger": merger}, dist=np.sort(loo[:, 0], axis=1)[:, -2])
        p = SimpleNamespace(query=merger[:576].clone(), shape=FULL_GRID)
        p.query[::2] = merger[576:1152:2].roll(1, dims=1)
        f = Fields(p, bank)
        ag, orig = original(f, "ag", 72)
        for arm in rec.arms():
            order, meta = rec.pick(f, arm, 72)
            self.assertTrue(meta["search_reused"])
            self.assertEqual(meta["risk_trace"]["r_first"], orig["r"])
            np.testing.assert_array_equal(order[:2], ag[:2])
            if arm == "recur_2":
                np.testing.assert_array_equal(order, ag)
            host = rec._Host(bank, arm)
            self.assertEqual(host.resident_bytes, merger.nbytes + 4 * 4 * (1 if arm == "recur_2" else 191))
            self.assertEqual(meta["reference_sha"], host.metadata["reference_sha"])
            for _ in range(2):
                fresh, info = host.pick(p, 72)
                np.testing.assert_array_equal(fresh, order)
                self.assertFalse(info["search_reused"])
                self.assertEqual(info["bank_bytes"], merger.nbytes)
                self.assertNotIn("risk_trace", info)

    def test_invalid_input(self):
        a, d, loo = np.ones(4), np.eye(4), np.zeros((3, 4))
        for x, distance, ref, k in ((a, d, loo, 5), (a, d, loo, 1), (a * np.nan, d, loo, 3),
                                    (a, d, loo[:1], 3), (a, d, loo[:, :3], 2), (a, d, loo * np.nan, 3),
                                    (a, d[:, :3], loo, 3), (a, d + 2, loo, 3)):
            with self.assertRaises(ValueError):
                rec.select(x, distance, ref, k)
        with self.assertRaises(KeyError):
            rec.select(a, d, loo, 2, "unknown")
        with self.assertRaises(TypeError):
            rec.pick(None, "recur_j", label=1)


if __name__ == "__main__":
    unittest.main()
