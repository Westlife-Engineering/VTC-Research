"""Synthetic CPU checks of R19 against the G17, G15 and G18 definitions."""

from types import SimpleNamespace as NS
import unittest

import numpy as np
import torch

import live_cuts as live
import simple_gate as sg
from frontend import Fields, FULL_GRID, P61, TAP, native
from route_arms import row_signature


def bank(normal):
    return NS(n=len(normal), normal=normal, stats={P61: live.bg.old.fit(normal)},
              source_sha="synthetic", normal_sha="synthetic-loo")


def replay(arm, maps, model, k=192):
    original, stats = model["p"]
    if arm == "m15_p_lf_j":
        branch, _, signals = live.bg.classify("b6_p_bin", maps, original, k)
    else:
        z = live.bg.old.standardize(maps[None].astype(float), original["layers"]).mean(1)
        high, value = sg.classify(stats["no_mean"], sg.raw(z)["no_mean"])
        branch = "H" if high[0] else "L"
        signals = dict(gate_value=float(value[0]))
    high_action = "X_OO_8_FO" if arm == "e17_p_no_mean" else "j12_joint"
    return branch, high_action if branch == "H" else "X_RO_2_FO", signals


def joint_oracle(a, gram, k):
    choices = [int(a.argmax())]
    distances = np.float32(1) - np.clip(gram, -1, 1)
    while len(choices) < k:
        score = np.minimum(a, distances[choices].min(0))
        score[choices] = -np.inf
        choices.append(int(score.argmax()))
    return np.asarray(choices)


class LiveCutsTest(unittest.TestCase):
    def test_interface(self):
        self.assertEqual(live.ARMS, ["e17_p_no_mean", "m15_p_lf_j", "c18_p_j"])
        for arm in live.ARMS:
            self.assertEqual(live.needs(arm), ((8, 16, 24), ("merger", "layer8", "layer16", "layer24")))
        with self.assertRaises(KeyError):
            live.needs("e17_s_no_mean")
        with self.assertRaises(TypeError):
            live.pick(None, live.ARMS[0], 192, label=1)

    def test_support_fit_and_scoring(self):
        rng = np.random.default_rng(314159)
        for n in (12, 32):
            for normal in (rng.random((n, 4, 576), dtype=np.float32),
                           np.zeros((n, 4, 576), np.float32)):
                product = bank(normal)
                model, _ = sg.learn(normal)
                ref, variants = model["p"]
                for arm in reversed(live.ARMS):
                    gate = live.SPECS[arm][0]
                    fit, new = live._fit(product, gate)
                    self.assertEqual(new, 16 if arm == "c18_p_j" else 0)
                    key = "mad" if gate == live.NO_MEAN else "PKB0131"
                    self.assertEqual(set(fit), {key, "layers"})
                    expected = ref[key] if key == "PKB0131" else variants["no_mean"]["mad"]
                    for pair, want in ((fit["layers"], ref["layers"]), (fit[key], expected)):
                        for x, y in zip(pair, want, strict=True):
                            np.testing.assert_array_equal(x, y)
                    for x in [*normal, np.ones((4, 576), dtype=np.float32)]:
                        self.assertEqual(live.classify(arm, x, fit), replay(arm, x, model))

    def test_threshold_and_removing_background(self):
        fit = dict(layers=(np.zeros((1, 4, 1)), np.ones((1, 4, 1))),
                   mad=(np.zeros(1), np.ones(1)))
        q = np.zeros((4, 576), np.float32)
        q[:, :2] = 1.8125
        other = q.copy()
        other[:, 2:] = 1.75
        for arm in ("e17_p_no_mean", "c18_p_j"):
            self.assertEqual(live.classify(arm, q, fit), live.classify(arm, other, fit))
        original = dict(layers=fit["layers"], PKB0131=fit["mad"])
        self.assertEqual(live.classify("m15_p_lf_j", q, original)[0], "L")
        self.assertEqual(live.classify("m15_p_lf_j", other, original)[0], "H")
        boundary = 1.255 * live.bg.old.MAD_TO_SD
        for x in (np.nextafter(boundary, 0.), boundary, np.nextafter(boundary, np.inf)):
            fit["mad"] = (np.array([-x]), np.ones(1))
            high, value = sg.classify(dict(mad=fit["mad"]), np.zeros(1))
            choice = live.classify("c18_p_j", np.zeros_like(q), fit)
            self.assertEqual(choice[0] == "H", bool(high[0]))
            self.assertEqual(choice[2], {"gate_value": float(value[0])})
        with self.assertRaises(ValueError):
            live.classify("c18_p_j", q[:, :-1], fit)
        with self.assertRaises(ValueError):
            live.classify("c18_p_j", q, fit, 32)

    def test_shared_support_and_residency(self):
        for arms in (live.ARMS, list(reversed(live.ARMS))):
            prod = bank(np.zeros((12, 4, 576), np.float32))
            prod.raw = {key: NS(nbytes=1000, is_pinned=lambda: True)
                        for key in live.needs(arms[0])[1]}
            hosts = [live.bind(prod, a) for a in arms]
            self.assertEqual(sum(h.new_statistic_bytes for h in hosts), 16)
            self.assertIs(hosts[0].fit["mad"], hosts[2].fit["mad"])
            for host in hosts:
                self.assertIs(host.fit["layers"], prod.stats[P61]["layers"])
                self.assertTrue(all(x is prod.raw[k] for k, x in host.raw.items()))
                self.assertEqual(host.metadata["tensor_bytes"], 4000)
                self.assertEqual(host.metadata["statistic_bytes"], 80)
                self.assertEqual(host.metadata["resident_bytes"], host.resident_bytes)
                self.assertEqual(host.resident_bytes, 4080)
                self.assertTrue(host.metadata["pinned"])

    def test_physical_search_and_live_actions(self):
        rng = np.random.default_rng(73)
        prod = bank(rng.uniform(.1, .3, size=(2, 4, 576)).astype(np.float32))
        model, _ = sg.learn(prod.normal)
        raw = torch.zeros(1152, 3584, dtype=torch.bfloat16)
        raw[:, :8] = torch.from_numpy(rng.normal(size=(1152, 8)))
        prod.raw = dict(merger=raw)
        for n in TAP:
            rows = torch.zeros(4608, 1280, dtype=torch.bfloat16)
            rows[:, 0] = 1
            prod.raw[f"layer{n}"] = rows
        bytes_expected = 2 * (576 * 3584 + 3 * 2304 * 1280) * 2
        for high in (False, True):
            patch = torch.zeros(2304, 1280, dtype=torch.bfloat16)
            patch[:, int(high)] = 1
            p = NS(shape=FULL_GRID, query=raw[:576].clone(), inverse=None,
                   blocks={n: patch for n in TAP})
            reference = Fields(p, prod)
            maps = reference.maps
            f = Fields(p, prod, {"a": None, "nn": None, "layer8": None})
            for arm in live.ARMS:
                branch, action, signals = replay(arm, maps, model)
                self.assertEqual(branch == "H", high)
                if action == "j12_joint":
                    expected = joint_oracle(maps[0], reference.gram, 192)
                else:
                    expected, _ = native.select(action, FULL_GRID, 192, reference.gram, maps[0],
                                                None if high else reference.residual)
                order, info = live.pick(f, arm)
                np.testing.assert_array_equal(order, expected)
                self.assertEqual((info["branch"], info["action"], info["signals"]),
                                 (branch, action, signals))
                self.assertEqual(info["tracks"], {action: 192})
                self.assertEqual(info["steps"], 192)
                self.assertEqual(info["residual_used"], not high)
                self.assertFalse(info["local_used"] or info["dual"])
                self.assertIsNone(info["x"])
                self.assertEqual(info["bank_bytes"], bytes_expected)
                self.assertEqual(info["maps_sha"], row_signature(maps))
                self.assertEqual(info["merger_sha"], row_signature(maps[0]))
                self.assertEqual(info["gram_sha"], row_signature(reference.gram))
                independent = live._Host(prod, arm)
                live_order, timed = independent.pick(p)
                np.testing.assert_array_equal(live_order, order)
                self.assertEqual(timed, {key: value for key, value in info.items()
                                         if key not in ("maps_sha", "merger_sha", "gram_sha")})
            self.assertEqual(f.transferred, 0)
            self.assertEqual(f.saved, {"a": None, "nn": None, "layer8": None})


if __name__ == "__main__":
    unittest.main()
