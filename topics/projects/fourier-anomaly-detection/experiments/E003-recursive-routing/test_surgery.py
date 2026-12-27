"""CPU synthetic checks for E003 top-down interventions, no model or dataset."""

from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
import torch

import online
import route_arms
import surgery as s
import tracks
from bank.policy import LOW_FIXED, LOW_LINEAR, SIDE, UP_RANK, UP_BASE, carried
from test_tracks import concentrated_case, normalized_gram


def stats(target, layers):
    # Set the normal location to force the desired route through the real policy.
    def pair(loc):
        return np.array([float(loc)]), np.ones(1)
    loc = 0.965 if target == "U" else -1.0
    shape = (1, layers, 1)
    return dict(layers=(np.full(shape, loc), np.ones(shape)),
                PKB0131=pair(10 if target in (LOW_FIXED, LOW_LINEAR) else -10),
                MS0297=pair(-10 if target == LOW_FIXED else 10))


def gates(target):
    return {s.P61: stats(target, 4), s.MERGER: stats(target, 1)}


def features(target, k, *, tie=False):
    g, a, r = concentrated_case(2 if k == 192 else 9)
    if target != "U":
        rng = np.random.default_rng(42)
        g, r = normalized_gram(rng), normalized_gram(rng)
    if tie:
        r = np.ones_like(g)
    return NS(p=NS(shape=(24, 24)), bank=NS(stats=gates(target)), a=torch.from_numpy(a),
              maps=np.stack([a, np.roll(a, 1), np.roll(a, 1), np.roll(a, 1)]),
              gram=g, residual=r, local=a[::-1].copy())


class SurgeryTest(unittest.TestCase):
    def test_identity_and_untouched_paths(self):
        self.assertEqual(len(s.ARMS), 20)
        for k in (72, 192):
            for target in (LOW_FIXED, LOW_LINEAR, SIDE, "U"):
                f = features(target, k)
                for prefix, parent in (("sp", s.P61), ("sm", s.MERGER)):
                    order, truth = route_arms.pick(f, parent, k, inspect=True)
                    self.assertEqual(truth["action"], UP_BASE if target == "U" else target)
                    for cut in s.INTERVENTIONS:
                        arm = f"{prefix}_{cut}"
                        with self.subTest(k=k, target=target, arm=arm):
                            rows, info = s.pick(f, arm, k)
                            for key in ("branch", "signals", "maps_sha"):
                                self.assertEqual(info[key], truth[key])
                            self.assertEqual((info["base"], info["intervention"]), (parent, cut))
                            if cut not in {
                                LOW_FIXED: ("rd_fo", "rd", "coverage", "residual", "both"),
                                LOW_LINEAR: ("rd_lr", "rd", "rc", "schedule", "coverage", "residual", "both"),
                                SIDE: ("local",),
                                "U": ("rc", "coverage", "residual", "both")
                            }[target]:
                                np.testing.assert_array_equal(rows, order)
                                self.assertEqual({key: info[key] for key in truth}, truth)

    def test_single_factor_and_factorial(self):
        # Independent single-track oracle with all settings specified explicitly.
        for target in (LOW_FIXED, LOW_LINEAR, SIDE):
            f = features(target, 72)
            for arm, (_, cut) in s.SPECS.items():
                with self.subTest(arm=arm, target=target):
                    side, lr = target == SIDE, target == LOW_LINEAR
                    local = side and cut != "local"
                    mode = "off" if side or cut in ("coverage", "both") else (
                        "linear" if lr and cut != "schedule" else "fixed")
                    rd = not side and cut not in ("rd_lr" if lr else "rd_fo", "rd", "residual", "both")
                    rc = lr and cut not in ("rc", "coverage", "residual", "both")
                    expected, _ = tracks.select(tracks.SIMPLE, 72, f.gram,
                                                f.local if local else f.maps[0], f.residual,
                                                weight=4 if side else 2, schedule=mode,
                                                residual_distance=rd, residual_cover=rc)
                    rows, info = s.pick(f, arm, 72)
                    np.testing.assert_array_equal(rows, expected)
                    self.assertEqual(info["local_used"], local)
                    self.assertEqual(info["residual_used"], rd or rc)
                    self.assertEqual((info["schedule"], info["residual_distance"], info["residual_cover"]),
                                     (mode, rd, rc))
                    self.assertFalse(info["dual"] or info["collapsed"])
                    self.assertEqual(info["tracks"], {target: 72})
                    self.assertIsNone(info["x"])

    def test_u_fixed_original_vs_online(self):
        for k in (72, 192):
            for tie in (False, True):
                f = features("U", k, tie=tie)
                for prefix, parent in (("sp", s.P61), ("sm", s.MERGER)):
                    _, original = route_arms.pick(f, parent, k)
                    self.assertEqual(original["x"], 0 if tie else carried(4, k))
                    self.assertEqual(original["action"], UP_RANK if tie else UP_BASE)
                    for cut in ("rc", "coverage", "residual", "both"):
                        arm = f"{prefix}_{cut}"
                        with self.subTest(k=k, arm=arm, tie=tie):
                            # Independently replay two full prefixes twice. The override
                            # uses the winner of the native parent, never a saved prediction.
                            args = (None, k, f.gram, f.maps[0])
                            opts = dict(trace=True, residual_cover=False,
                                        schedule="off" if cut in ("coverage", "both") else "fixed")
                            fixed, locked = tracks.select(*args, **opts, fixed_winner=original["action"])
                            live, auto = tracks.select(*args, **opts)
                            self.assertEqual(locked["action"], original["action"])
                            self.assertEqual(auto["action"], UP_RANK)
                            self.assertEqual(locked["prefixes"], auto["prefixes"])
                            self.assertEqual(auto["prefixes"][UP_RANK], auto["prefixes"][UP_BASE])
                            self.assertEqual(auto["x"], 0)
                            np.testing.assert_array_equal(fixed, live)
                            with patch.object(tracks, "_Track", wraps=tracks._Track) as track:
                                rows, info = s.pick(f, arm, k)
                                self.assertEqual(track.call_count, 1)
                            np.testing.assert_array_equal(rows, fixed)
                            self.assertTrue(info["collapsed"])
                            self.assertFalse(info["dual"] or info["residual_used"])
                            self.assertEqual((info["x"], info["action"], info["steps"]), (0, UP_RANK, k))
                            self.assertNotIn("prefix", info)

    def test_distinguishing_counterexamples(self):
        # Distinguish changed order from the stronger claim of changed final membership.
        for target, cut in ((LOW_FIXED, "rd_fo"), (LOW_LINEAR, "rd_lr"), (LOW_LINEAR, "rc"),
                            (LOW_LINEAR, "schedule"), (SIDE, "local"), (LOW_LINEAR, "coverage")):
            with self.subTest(target=target, cut=cut):
                f = features(target, 192)
                original, _ = s.pick(f, "sm_identity")
                changed, _ = s.pick(f, "sm_" + cut)
                self.assertNotEqual(set(changed), set(original))
                if cut in ("rc", "schedule", "coverage"):
                    self.assertEqual(changed[0], original[0])

    def test_cpu_online_paths(self):
        gen = torch.Generator().manual_seed(42)
        def data(*shape):
            return torch.randn(*shape, generator=gen, dtype=torch.bfloat16)

        # Multiple merger chunks, toy dimensions. Layer taps keep their true 1280 columns.
        p = NS(shape=(24, 24), query=data(576, 8), inverse=None,
               blocks={n: data(2304, 1280) for n in (8, 16, 24)})
        raw = dict(merger=data(2053, 8), window3=torch.stack([torch.zeros(576), torch.ones(576)]))
        raw.update({f"layer{n}": data(16, 1280) for n in (8, 16, 24)})
        for arm, target in (("sm_residual", LOW_LINEAR), ("sp_both", LOW_LINEAR),
                            ("sm_local", SIDE), ("sm_identity", SIDE), ("sm_rd_lr", LOW_LINEAR)):
            with self.subTest(arm=arm):
                parent, cut = s.SPECS[arm]
                bank = NS(raw=raw, stats=gates(target), n=4, source_sha="bank", normal_sha="loo")
                taps, keys = s.needs(arm)
                self.assertEqual(taps, (8, 16, 24) if parent == s.P61 else ())
                self.assertEqual("window3" in keys, cut != "local")
                with patch.object(s, "Product", return_value=bank) as load:
                    host = s.preload("product", arm, pin=False)
                    load.assert_called_once_with("product", keys, pin=False)
                self.assertEqual(host.metadata["statistic_bytes"], 96 if parent == s.P61 else 48)
                self.assertEqual(host.resident_bytes, sum(raw[t].nbytes for t in keys)
                                 + host.metadata["statistic_bytes"])
                quality = s.Fields(p, bank)
                order, ref = s.pick(quality, arm, 72)
                field = host.fields(p, host)
                self.assertTrue(torch.equal(field.a, quality.a))
                self.assertEqual(field._sim_parts is None, cut in ("residual", "both"))
                with patch.object(s, "row_signature", side_effect=AssertionError):
                    rows, info = host.pick(p, 72)
                np.testing.assert_array_equal(rows, order)
                expected = sum(raw[t].nbytes for t in keys if t != "window3" or info["local_used"])
                self.assertEqual(info.pop("bank_bytes"), expected)
                ref.pop("maps_sha")
                self.assertEqual(info, ref)
                self.assertTrue(set(info).isdisjoint({"score", "yes", "no", "selected", "k",
                                                       "position_hash", "visual_hash", "grid",
                                                       "position_hash_full", "mask_hash", "ids_hash",
                                                       "n", "text_rows"}))

    def test_bind_shared(self):
        # Test the pinned contract with fake tensors only. No allocator or device access.
        fields = s.needs("sp_identity")[1]
        raw = {key: NS(nbytes=100, is_pinned=lambda: True) for key in fields}
        shared = NS(raw=raw, stats=gates(SIDE), n=4, source_sha="bank", normal_sha="loo",
                    normal=np.zeros(4), dist=np.zeros(4))
        extensions = {"sp_identity": "surgery", "sm_local": "surgery"}
        with patch.object(online, "Product", return_value=shared) as load, patch.object(online, "prewarm"):
            runner = online.Online(list(extensions), ["product"], extensions=extensions)
            load.assert_called_once_with("product", set(fields))
        self.assertEqual(runner.resident, {"sp_identity": 596, "sm_local": 148})
        self.assertEqual(runner.execution_payload_bytes, 500 + 96 + 48 + 64)
        self.assertIs(runner.source["product", "sm_local"].raw["merger"], raw["merger"])
        self.assertEqual(set(runner.source["product", "sm_local"].raw), {"merger"})

    def test_guards(self):
        with self.assertRaises(KeyError):
            s.needs("unknown")
        f = features(SIDE, 192)
        with self.assertRaises(ValueError):
            s.pick(f, "sm_local", 191)
        for key in ("label", "score", "id", "mask"):
            with self.assertRaises(TypeError):
                s.pick(f, "sm_local", **{key: True})
        f.p.shape = (25, 24)
        with self.assertRaises(ValueError):
            s.pick(f, "sm_local")


if __name__ == "__main__":
    unittest.main()
