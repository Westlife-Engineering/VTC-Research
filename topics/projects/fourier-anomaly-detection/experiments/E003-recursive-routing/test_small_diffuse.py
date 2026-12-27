"""G70 synthetic gate, physical-source and transition checks."""
from collections import Counter, defaultdict
from copy import deepcopy
import json
import unittest

import numpy as np

import small_diffuse as sd
from test_keep_diffuse import fixture


def field(region):
    x = np.zeros((4, 576), np.float32)
    if region == "U":
        x[1:, :8] = 1.
    if region == "B":
        x[1:] = 1.
    return x


class SmallDiffuse(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        normal = np.zeros((12, 4, 576), np.float32)
        cls.parent = sd.ld.learn(normal)[0]
        cls.fits = {b: sd.rg.fit(normal)[0] for b in sd.BANKS}

    def make(self, code, calibration=False):
        data = {b: field(r) for b, r in zip(sd.BANKS, code, strict=True)}
        item, orig, g06, traj, low, _, g15, _, g34, g35, live = fixture(data["full"], self.parent)
        g22 = {}
        for bank in sd.BANKS[1:]:
            x = data[bank]
            high, value = sd.rg.score(x, self.fits[bank])["pkb"]
            a = sd.arm(bank, "ub", False)
            g22[a] = sd.rg.decision(high, value, a, "pkb", x, orig)
        blocks = orig, g06, traj, low, g15, g22, g34, g35, live
        if calibration:
            item.update(role="calibration", label=0, tiny=False)
            for block in blocks:
                for r in block.values():
                    r.update(role="calibration", hit=None, defect=None, coverage=None)
        return item, data, self.parent, self.fits, blocks

    def test_design(self):
        self.assertEqual(len(sd.CELLS), 12)
        self.assertEqual(sd.config()["arms"], [
            "r70_typical_ub_local", "r70_typical_j_local", "r70_typical_j_bin",
            "r70_whole_ub_local", "r70_whole_j_local", "r70_whole_j_bin"])
        self.assertEqual(sd.CELLS.keys() - sd.SPECS.keys(), {
            "b6_p_bin", "m15_p_lf_j", "r34_p_111", "r35_j_local",
            "r22_whole_pkb", "r22_typical_pkb"})
        self.assertNotIn("G38", sd.PARENTS)
        with self.assertRaises(ValueError):
            sd.arm("cycle", "j", True)
        with self.assertRaises(ValueError):
            sd.arm("whole", "ub", "local")

    def test_dispatch_and_binary_controls(self):
        flows = defaultdict(Counter)
        for i, code in enumerate(("LUB", "UBL", "BLU", "LLU", "UUB", "BBL")):
            args = self.make(code, i % 2 == 1)
            rows = sd.derive(*args, flows)
            self.assertEqual([r["arm"] for r in rows], sd.ARMS)
            json.dumps(rows, allow_nan=False)
            for r in rows:
                bank, high, local = sd.SPECS[r["arm"]]
                region = code[sd.BANKS.index(bank)]
                self.assertEqual(r["region"], region)
                self.assertEqual(r["branch"], region if local or region == "L" else "H")
                self.assertEqual(r["signals"].keys(), {"PKB0131", "CP31"}
                                 if local and region != "L" else {"PKB0131"})
                if region == "L":
                    self.assertIsNone(r["cp31"])
                else:
                    self.assertAlmostEqual(r["cp31"], {"B": .25, "U": 1.}[region])
                self.assertEqual(r["maps_sha"], sd.g.sha_array(args[1][bank]))
                self.assertEqual(r["query_mode"], r["fit_mode"])
                self.assertEqual(r["parent_arm"], sd.arm("full", high, local))
                self.assertEqual(r["binary_arm"], sd.arm(bank, high, False))
                action = sd.bi.LOW if region == "L" else (
                    sd.kd.SIDE if region == "B" and local else sd.HIGH[high])
                self.assertEqual(r["action"], action)
                j = action == sd.dr.J
                src = args[-1][2 if j else 0][action]
                self.assertTrue(all(r[key] == src[key] for key in sd.bi.SOURCE))
                self.assertEqual(r["action_source"], "R12" if j else "R01")
        records = list(sd.transitions(flows, 6))
        self.assertEqual(sum(row["images"] for row in records), 6 * 12)
        self.assertTrue(any(row["to_b"] for row in records))
        self.assertTrue(any(row["from_b"] for row in records))
        for row in records:
            if row["new_branch"] != "B" or row["arm"] == row["binary_arm"]:
                self.assertEqual(row["binary_abs_delta"], 0)
                self.assertEqual(row["binary_set_changed"], 0)
            if row["role"] == "calibration":
                self.assertEqual(row["size"], "calibration")
        flows.pop(next(iter(flows)))
        with self.assertRaises(ValueError):
            list(sd.transitions(flows, 6))

    def test_fits_match_and_drift(self):
        sd.verify_fits(self.parent, self.fits)
        bad = deepcopy(self.fits)
        bad["whole"][0]["layers"][0][0, 0, 0] += 1
        with self.assertRaises(ValueError):
            sd.verify_fits(self.parent, bad)
        bad = deepcopy(self.fits)
        bad["typical"][1]["pkb"]["mad"][0][0] += 1
        with self.assertRaises(ValueError):
            sd.verify_fits(self.parent, bad)

    def test_original_mean_term_and_cp_excluding_merger(self):
        # Identical query, different support fits. Merger alone can lift PKB,
        # but with zero positive middle mass the concentration is exactly 0.
        x = np.zeros((4, 576), np.float32)
        x[0] = 1.
        data = {b: x.copy() for b in sd.BANKS}
        fits = {}
        for bank in sd.BANKS:
            layers = np.zeros((1, 4, 1)), np.ones((1, 4, 1))
            mad = np.array([1. if bank == "whole" else 0.]), np.array([.01])
            fits[bank] = (dict(layers=layers, PKB0131=mad),
                          {k: dict(mad=mad) for k in ("pkb", "no_mean")})
        data["typical"][2, :48] = 1.
        result = sd.regions(data, fits)
        self.assertEqual([result[b][0] for b in sd.BANKS], ["B", "U", "L"])
        sig = result["full"][1]
        self.assertAlmostEqual(sig["PKB0131"], .25 * 1.0625 / .01 / sd.g.old.MAD_TO_SD)
        self.assertEqual(sig["CP31"], 0.)
        self.assertEqual(result["typical"][1]["CP31"], 1.)
        self.assertNotIn("CP31", result["whole"][1])
        data["typical"][0, 1] = 0.
        with self.assertRaises(ValueError):
            sd.regions(data, fits)

    def test_corruption(self):
        args = self.make("UBL")
        for index, name, key, value in (
                (0, sd.g.P61, "maps_sha", "0"*64), (0, sd.kd.SIDE, "order", []),
                (1, "b6_p_bin", "signals", {"PKB0131": -1.}), (2, sd.dr.J, "readout_arm", "@R01/ag"),
                (4, "m15_p_lf_j", "position_hash", "0"*64),
                (5, "r22_typical_pkb", "maps_sha", "0"*64),
                (5, "r22_whole_pkb", "score", -1.), (6, "r34_p_111", "steps", 370),
                (7, "r35_j_local", "source_run", "R12"), (8, "m15_p_lf_j", "order", [])):
            bad = deepcopy(args)
            bad[-1][index][name][key] = value
            with self.subTest(arm=name, field=key), self.assertRaises((ValueError, AssertionError)):
                sd.derive(*bad, defaultdict(Counter))
        args[1]["typical"][2, 0] = .5
        with self.assertRaises(ValueError):
            sd.derive(*args, defaultdict(Counter))


if __name__ == "__main__":
    unittest.main()
