"""Synthetic CPU tests for R40. Uses no query, fit or prediction files."""

from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
import torch

import fork_router as live
import component_replay as g34
import diffuse_replay as g35
from frontend import Fields, FULL_GRID, P61, TAP
import tracks


def reference(arm, maps, fit, k):
    region, action, signals = g35.old.policy(maps, fit, k)
    if arm == "r34_p_111":
        source = g35.old.UP_RANK if region == "U" else action
        chosen = g34.dispatch(region, source, "111")[1]
    else:
        chosen = g35.dispatch(region, *g35.SPECS[arm])
    return region, chosen, {key: val for key, val in signals.items() if key != "MS0297"}


def fixed_stats():
    return dict(layers=(np.zeros((1, 4, 1)), np.ones((1, 4, 1))),
                PKB0131=(np.zeros(1), np.array([.1])), MS0297=(np.array([5.]), np.ones(1)))


def axis(rows, count=0):
    x = torch.zeros(rows, 8, dtype=torch.bfloat16)
    x[:count, 1] = 1
    x[count:, 0] = 1
    return x


def synthetic():
    # A is one on cell 0. The window reverses that cell's rank and moves its unit
    # value to the last cell, so an accidental plain/local swap is observable.
    window = torch.stack([torch.zeros(576), torch.ones(576)])
    window[0, 0] = 2
    raw = dict(merger=axis(576), window3=window)
    raw.update({f"layer{t}": axis(2304) for t in TAP})
    return NS(n=1, raw=raw, stats={P61: fixed_stats()}, source_sha="source", normal_sha="normal")


def joint_order(a, gram, k):
    picked = [int(a.argmax())]
    dist = np.float32(1) - np.clip(gram, -1, 1)
    while len(picked) < k:
        score = np.minimum(a, dist[picked].min(0))
        score[picked] = -np.inf
        picked.append(int(score.argmax()))
    return np.asarray(picked)


class ForkRouterTest(unittest.TestCase):
    def test_names_and_support(self):
        self.assertEqual(live.ARMS, [g34.cells("p")["111"], g35.name("j", "local"),
                                     g35.name("j", "plain")])
        self.assertEqual(live.PLAIN, g35.RAW)
        with self.assertRaises(KeyError):
            live.needs("r35_j_raw")
        with self.assertRaises(TypeError):
            live.pick(None, live.ARMS[0], label=1)
        prod = synthetic()
        prod.raw = {key: NS(nbytes=x.nbytes, is_pinned=lambda: True) for key, x in prod.raw.items()}
        for arm in live.ARMS:
            host = live.bind(prod, arm)
            required = ("merger", "layer8", "layer16", "layer24")
            if arm != "r35_j_plain":
                required += ("window3",)
            self.assertEqual(live.needs(arm), (TAP, required))
            self.assertEqual(set(host.raw), set(required))
            self.assertTrue(all(host.raw[key] is prod.raw[key] for key in required))
            self.assertEqual(set(host.fit), {"layers", "PKB0131"})
            self.assertTrue(all(host.fit[key] is prod.stats[P61][key] for key in host.fit))
            self.assertEqual(host.new_statistic_bytes, 0)
            self.assertEqual(host.metadata["statistic_bytes"], 80)
            self.assertEqual(host.resident_bytes, 80 + sum(prod.raw[key].nbytes for key in required))
            self.assertEqual(host.metadata["window_resident_bytes"], 4608 if "window3" in required else 0)

    def test_equivalence(self):
        gen = np.random.default_rng(40)
        normal = gen.random((12, 4, 576), dtype=np.float32)
        full = g35.old.fit(normal)
        for k in (72, 192):
            for maps in (*normal, np.zeros((4, 576), np.float32), np.ones((4, 576), np.float32)):
                fit = {key: full[key] for key in ("layers", "PKB0131")}
                for arm in live.ARMS:
                    self.assertEqual(live.classify(arm, maps, fit, k), reference(arm, maps, full, k))
        with self.assertRaises(ValueError):
            live.classify(live.ARMS[0], normal[0], fit, 96)

    def test_gate_boundaries(self):
        full = fixed_stats()
        maps = np.zeros((4, 576), np.float32)
        edge = g35.old.RISK_THRESHOLD * g35.old.MAD_TO_SD
        for y in (np.nextafter(edge, 0.), edge, np.nextafter(edge, np.inf)):
            full["PKB0131"] = (np.array([-y]), np.ones(1))
            fit = {key: full[key] for key in ("layers", "PKB0131")}
            for arm in live.ARMS:
                observed = live.classify(arm, maps, fit)
                self.assertEqual(observed, reference(arm, maps, full, 192))
                if observed[0] != "L":
                    self.assertEqual((observed[0], observed[2]["CP31"]), ("B", 0.))
        # Equal unit mass at 110 versus 111 cells straddles CP31 at k=192.
        for k, limit in ((72, 41), (192, 110)):
            for count, branch in ((limit, "U"), (limit + 1, "B")):
                maps.fill(0)
                maps[1:, :count] = 1
                for arm in live.ARMS:
                    actual = live.classify(arm, maps, fit, k)
                    self.assertEqual(actual[0], branch)
                    self.assertEqual(actual, reference(arm, maps, full, k))

    def test_independent_search_and_actions(self):
        prod = synthetic()
        # Only reduce the tapped feature width for CPU. All 2304 query subrows
        # and their four-way aggregation are exercised by the actual Fields path.
        with patch("frontend._patches", side_effect=lambda x, cells, device, inverse: x) as taps:
            for region, cells, k in (("L", 0, 72), ("U", 1, 192), ("B", 576, 192)):
                p = NS(shape=FULL_GRID, query=axis(576, 1), inverse=None,
                       blocks={t: axis(2304, 4 * cells) for t in TAP})
                maps = np.zeros((4, 576), np.float32)
                maps[0, 0] = 1
                maps[1:, :cells] = 1
                ref = Fields(p, prod)
                for arm in live.ARMS:
                    expected = reference(arm, maps, prod.stats[P61], k)
                    self.assertEqual(expected[0], region)
                    order, info = live.pick(NS(p=p, bank=prod), arm, k)
                    self.assertEqual((info["branch"], info["action"], info["signals"]), expected)
                    action = expected[1]
                    local = action == "A5_side_3"
                    selector = "A5_side_3" if action == "plain_4" else action
                    self.assertEqual(info["selector_action"], selector)
                    self.assertEqual(info["tracks"], {action: k})
                    self.assertEqual(info["steps"], k)
                    self.assertEqual(info["residual_used"], region == "L")
                    self.assertEqual(info["local_used"], local)
                    self.assertFalse(info["dual"])
                    self.assertIsNone(info["x"])
                    anomaly = maps[0].copy()
                    if local:
                        anomaly[0], anomaly[-1] = 0., 1.
                    self.assertEqual(info["anomaly_sha"], live.row_signature(anomaly))
                    self.assertEqual(info["maps_sha"], live.row_signature(maps))
                    self.assertEqual(info["merger_sha"], live.row_signature(maps[0]))
                    self.assertEqual(info["gram_sha"], live.row_signature(ref.gram))
                    if action == "j12_joint":
                        oracle = joint_order(anomaly, ref.gram, k)
                    else:
                        residual = ref.residual if region == "L" else None
                        oracle = tracks.select(selector, k, ref.gram, anomaly, residual)[0]
                    np.testing.assert_array_equal(order, oracle)
                    self.assertEqual(info["window_bytes"], 4608 if local else 0)
                    self.assertEqual(info["window_resident_bytes"], 0 if arm == "r35_j_plain" else 4608)
                    base = 2 * 8 * (576 + 3 * 2304)
                    self.assertEqual(info["bank_bytes"], base + info["window_bytes"])
                    self.assertEqual(info["resident_bytes"], base + info["window_resident_bytes"] + 80)
                fresh, plain = prod._r40_hosts[arm].pick(p, k)
                np.testing.assert_array_equal(fresh, order)
                self.assertEqual(plain, {key: val for key, val in info.items() if not key.endswith("_sha")})
            self.assertEqual(taps.call_count, 3 * 4 * 3)


if __name__ == "__main__":
    unittest.main()
