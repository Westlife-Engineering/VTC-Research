"""R43 synthetic CPU tests. The worker contract uses stand-ins, with no device access."""
import hashlib
import json
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np

import band_dose as bd


IMAGE = "0123456789abcdef"*4


def fixture():
    # Four full bottom bins and one half-full. Each top bin has seven of its 24 cells.
    lower = list(range(108))
    upper = [24*b + j for b in range(12, 24) for j in range(7)]
    return np.array(lower + upper, dtype=np.int64)[::-1].copy(), np.linspace(0, 2, 576, dtype=np.float32)


def rng(stage, i):
    key = f"42/r43/{IMAGE}/{stage}/{i}".encode("ascii")
    return np.random.default_rng(int(hashlib.sha256(key).hexdigest(), 16))


class BandDose(unittest.TestCase):
    def test_two_stage_draw_and_shared_endpoints(self):
        order, a = fixture()
        old, before = order.copy(), a.copy()
        # Independent construction with known occupancies, stable ordering and half capacities.
        pools = [[], []]
        for b, n in [(4, 12)] + [(k, 7) for k in range(12, 24)]:
            gen = rng("bin", b)
            start = 24*b
            left = gen.permutation(np.arange(start, start+n))
            right = gen.permutation(np.arange(start+n, start+24))
            pools[b//12].extend(zip(left, right))
        draws = np.array([[pairs[j] for j in rng("half", h).permutation(len(pairs))[:12]]
                          for h, pairs in enumerate(pools)], dtype="<i8")
        digest = hashlib.sha256(draws.tobytes()).hexdigest()
        results = {}
        for arm in reversed(bd.ALL):
            result, t = bd.select(order, a, IMAGE, "L", arm)
            results[arm] = result
            self.assertEqual(tuple(t), bd.TRACE)
            self.assertEqual((t["capacity_bottom"], t["capacity_top"], t["m"]), (12, 84, 12))
            self.assertEqual(t["pair_sha"], digest)
            self.assertEqual(t["parent_order_sha"], hashlib.sha256(order.astype("<i8").tobytes()).hexdigest())
            expected = order.copy()
            for half, mode in enumerate((bd.BOTTOM, bd.TOP)):
                enabled = arm in (mode, bd.BOTH)
                expected_delta = 0.
                if enabled:
                    for orig, replacement in draws[half]:
                        expected[order == orig] = replacement
                        expected_delta += float(a[replacement]) - float(a[orig])
                prefix = ("bottom", "top")[half]
                self.assertEqual(t["swap_"+prefix], 12*int(enabled))
                self.assertAlmostEqual(t["delta_a_"+prefix], expected_delta/192, places=14)
            np.testing.assert_array_equal(result, expected)
            self.assertEqual(len(set(result)), 192)
            self.assertEqual(t["swaps"], len(set(order)-set(result)))
            self.assertEqual(t["mean_a_before"], float(a[order].mean(dtype=np.float64)))
            self.assertEqual(t["mean_a_after"], float(a[result].mean(dtype=np.float64)))
            self.assertEqual(result.dtype, np.int64)
            json.dumps(t, allow_nan=False)
        bottom, top, both = (results[arm] for arm in bd.ARMS)
        self.assertFalse(((bottom != order) & (top != order)).any())
        np.testing.assert_array_equal(both, np.where(order != bottom, bottom, top))
        np.testing.assert_array_equal(order, old)
        np.testing.assert_array_equal(a, before)

    def test_ties_stable_and_order_independent_pool(self):
        order, a = fixture()
        a.fill(0.)
        x, trace = bd.select(order.tolist(), a, IMAGE, "L", bd.BOTH)
        y, again = bd.select(order[::-1], a, IMAGE, "L", bd.BOTH)
        np.testing.assert_array_equal(x // 24, order // 24)
        np.testing.assert_array_equal(x, y[::-1])
        self.assertEqual(trace["pair_sha"], again["pair_sha"])
        self.assertEqual(trace["swaps"], 24)
        self.assertEqual(trace["delta_a_bottom"], trace["delta_a_top"])
        other = bd.select(order, a, IMAGE[:-1]+"0", "L", bd.BOTH)[1]
        self.assertNotEqual(trace["pair_sha"], other["pair_sha"])

    def test_zero_capacity_and_h_are_identical(self):
        order, a = fixture()
        lower_full = np.r_[np.arange(96), np.arange(288, 576, 3)]
        for base, branch, cap in ((order, "H", (12, 84, 12)), (lower_full, "L", (0, 96, 0)),
                                  (575-lower_full, "L", (96, 0, 0)), (np.arange(192), "L", (0, 0, 0))):
            for arm in bd.ALL:
                result, trace = bd.select(base, a, IMAGE, branch, arm)
                np.testing.assert_array_equal(result, base)
                self.assertEqual((trace["capacity_bottom"], trace["capacity_top"], trace["m"]), cap)
                self.assertEqual(trace["swaps"], 0)
                self.assertEqual(trace["mean_a_before"], trace["mean_a_after"])

    def test_permuted_spatial_layout(self):
        order, a = fixture()
        idx = np.random.default_rng(91).permutation(576)
        moved = np.empty_like(a)
        moved[idx] = a
        for mode in bd.ARMS:
            x, _ = bd.select(order, a, IMAGE, "L", mode)
            y, _ = bd.select(idx[order], moved, IMAGE, "L", mode)
            np.testing.assert_array_equal(y, idx[x])

    def test_invalid(self):
        order, a = fixture()
        for bad in (order[:191], order.astype(float), np.zeros(192, int), order+576, order-576):
            with self.assertRaises(ValueError):
                bd.select(bad, a, IMAGE, "L", bd.BOTTOM)
        for bad in (a[:575], a.astype(float), a-1, a+1, np.full_like(a, np.nan), np.full_like(a, np.inf)):
            with self.assertRaises(ValueError):
                bd.select(order, bad, IMAGE, "L", bd.BOTTOM)
        for key, branch in ((IMAGE, "U"), ("b"*63, "H"), ("z"*64, "L")):
            with self.assertRaises(ValueError):
                bd.select(order, a, key, branch, bd.TOP)
        with self.assertRaises(KeyError):
            bd.select(order, a, IMAGE, "L", "r43_other")

    def test_worker_uses_one_image_and_rejects_state_leak(self):
        order, a = fixture()
        row = dict(steps=192, action="lf", branch="L", merger_sha="stamp", gate_arm="gate")
        host = NS(NO_MEAN="gate", JOINT="j", bg=NS(old=NS(LOW_FIXED="lf")),
                  needs=lambda arm: ((8, 16, 24), ("merger", "layer8", "layer16", "layer24")),
                  _fit=lambda bank, gate: ("fit", 0),
                  _execute=Mock(return_value=(order, dict(row, bank_bytes=10))),
                  pick=Mock(return_value=(order, dict(row, bank_bytes=20))))
        f = NS(bank=object(), p=NS(query=object()), a=NS(cpu=lambda: NS(numpy=lambda: a)))
        modules = {"live_cuts": host, "route_arms": NS(row_signature=lambda x: "stamp"),
                   "runio": NS(sha_tensor=lambda x: IMAGE)}
        with patch.dict(sys.modules, modules):
            for arm in bd.ALL:
                result, meta = bd.pick(f, arm)
                expected, trace = bd.select(order, a, IMAGE, "L", arm)
                np.testing.assert_array_equal(result, expected)
                self.assertEqual(meta, dict(row, parent_arm=bd.PARENT, **trace))
            host._execute.assert_called_once_with(f, bd.PARENT, "fit", 192, True)
            host.pick.assert_called_once_with(f, bd.PARENT, 192)
            f.p.query = object()
            with self.assertRaises(ValueError):
                bd.pick(f, bd.TOP)
            with self.assertRaises(ValueError):
                bd.pick(f, bd.TOP, 72)


if __name__ == "__main__":
    unittest.main()
