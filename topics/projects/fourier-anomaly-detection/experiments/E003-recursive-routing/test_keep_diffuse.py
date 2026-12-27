"""G50 tests using only synthetic G30-style records."""

from collections import Counter, defaultdict
from copy import deepcopy
import unittest

import numpy as np

import keep_diffuse as k
from test_layer_drop import fixture as base_fixture
from test_joint_diagnostics import sample


def fixture(full, fits):
    rec = sample()
    blocks = base_fixture(rec, full, fits)
    orig, g06, traj, low, g02, g15 = blocks[:6]
    g30 = {r["arm"]: r for r in k.ld.derive(rec, full, fits, blocks, Counter())}
    p = orig[k.g.P61]
    for name, base in (("b6_p_bin", k.g.P61), ("b6_h_bin", "r_no24")):
        row = g06[name]
        row.update(base=base, mode="bin", dual=False, local_used=False,
                   residual_used=row["branch"] == "L", tracks={row["action"]: 192})
    h = g02["r_no24"]
    signature = g06["b6_h_bin"]["maps_sha"]
    b, a, signals = k.dm.bg.classify("b6_h_l", full[[0, 1, 2]], fits[1]["h"][0])
    _, a, x = k.g.resolve((b, a, signals), k.g.disagreement(orig))
    g06["b6_h_l"] = dict(orig[a], arm="b6_h_l", branch=b, action=a, x=x, signals=signals,
                          maps_sha=signature, steps=370 if b == "U" else 192)
    assert b == h["branch"]
    j = "m15_p_lf_j"
    live = {j: dict(g15[j], readout_arm=j, maps_sha=p["maps_sha"])}
    g34, g35 = {}, {}
    branch = p["branch"]
    for high, name, group in (("ub", "r34_p_111", g34), ("j", "r35_j_local", g35)):
        action = k.dr.dispatch(branch, high, "local")
        run = "R01"
        if high == "ub":
            src = p if branch == "B" else orig[action]
            extra = dict(mode="111", base=k.g.P61)
        else:
            src = orig[action] if branch != "U" else live[j]
            if branch == "U":
                run = "R19"
            extra = dict(high=high, mode="local", maps_sha=p["maps_sha"],
                         signals={a: v for a, v in p["signals"].items() if a != "MS0297"})
        group[name] = dict(arm=name, source_arm=src["arm"], source_run=run,
                           action=action, x=None, branch=branch, **extra,
                           **{key: src[key] for key in k.bi.SOURCE})
    return rec, orig, g06, traj, low, g02, g15, g30, g34, g35, live


def example(kind):
    x = np.zeros((4, 576), np.float32)
    if kind == "B":
        x.fill(1.)
    elif kind == "U":
        x[:, :8] = 1.
    elif kind == "BL":
        x[2] = 1.
    elif kind == "UB":
        x.fill(.005)
        x[2, :8] = 2.
    elif kind == "BU":
        x[2] = 1.
        x[1, :8] = 2.
    return x


class KeepDiffuse(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fits = k.ld.learn(np.zeros((12, 4, 576), np.float32))[0]

    def test_alias_and_dispatch(self):
        self.assertEqual(len(k.ARMS), 6)
        self.assertEqual(k.binary("no24", "ub"), "b6_h_bin")
        self.assertEqual(k.arm("all", "j"), "r35_j_local")
        self.assertEqual(k.arm("all", "ub"), "r34_p_111")
        for h in k.HIGH:
            for b in ("L", "B", "U"):
                self.assertEqual(k.dispatch(b, h), k.dr.dispatch(b, h, "local"))
        with self.assertRaises(ValueError):
            k.dispatch("H", "j")
        with self.assertRaises(TypeError):
            k.dispatch("B", "j", score=1)

    def test_routes_and_changes(self):
        counts = defaultdict(Counter)
        for case in ("L", "U", "B", "BL", "UB", "BU"):
            x = example(case)
            inputs = fixture(x, self.fits)
            rec, orig, g06, traj = inputs[:4]
            self.assertEqual(orig[k.g.P61]["branch"], case[0])
            actual = k.derive(*inputs, counts)
            self.assertEqual([r["arm"] for r in actual], k.ARMS)
            for row in actual:
                d, high = k.SPECS[row["arm"]]
                gate = k.g.classify(x, self.fits[0][d], k.ld.KEEP[d], False)
                branch = gate[0]
                if d == "no16":
                    self.assertEqual(branch, case[-1])
                self.assertEqual(row["branch"], branch)
                self.assertEqual(row["signals"], {"PKB0131": gate[2]["PKB0131"]})
                self.assertEqual(row["cp_pass"], None if branch == "L" else branch == "U")
                self.assertEqual(row["binary_arm"], k.binary(d, high))
                self.assertEqual(row["maps_sha"], k.g.sha_array(x[list(k.ld.KEEP[d])]))
                self.assertEqual(row["action"], k.dr.dispatch(branch, high, "local"))
                source = (traj if row["action"] == k.dr.J else orig)[row["action"]]
                self.assertTrue(all(row[key] == source[key] for key in k.bi.SOURCE))
                if branch == "B":
                    self.assertEqual(row["action_source"], "R01")
                    self.assertEqual(row["action"], k.SIDE)
        self.assertEqual(sum(s["images"] for s in counts.values()), 36)
        self.assertGreater(sum(s["to_b"] for s in counts.values()), 0)
        self.assertGreater(sum(s["from_b"] for s in counts.values()), 0)

    def test_gate_edges(self):
        pkb = k.g.old.RISK_THRESHOLD
        cp = k.g.old.CONCENTRATION_THRESHOLD
        k.check_gate("U", dict(PKB0131=pkb, CP31=cp), cp=True)
        k.check_gate("B", dict(PKB0131=pkb, CP31=np.nextafter(cp, 0.)), cp=True)
        k.check_gate("L", dict(PKB0131=np.nextafter(pkb, 0.)))
        with self.assertRaises(ValueError):
            k.check_gate("L", dict(PKB0131=pkb))
        with self.assertRaises(ValueError):
            k.check_gate("B", dict(PKB0131=pkb, CP31=cp), cp=True)

    def test_corruption(self):
        inputs = fixture(example("U"), self.fits)
        for i, arm, field, value in (
                (1, k.SIDE, "score", -1), (2, "b6_h_l", "signals", {"PKB0131": 0.}),
                (2, "b6_h_bin", "maps_sha", "0"*64), (3, k.dr.J, "readout_arm", "@R01/ag"),
                (5, "r_no16", "x", -1), (5, "r_no8", "branch", "B"),
                (6, "m15_p_lf_j", "signals", {}), (7, "r30_no24_pkb_j", "order", []),
                (7, "r30_no16_pkb_ub", "signals", {"PKB0131": 1.}),
                (8, "r34_p_111", "source_arm", k.SIDE), (9, "r35_j_local", "source_run", "R12"),
                (10, "m15_p_lf_j", "maps_sha", "0"*64)):
            broken = deepcopy(inputs)
            broken[i][arm][field] = value
            with self.subTest(arm=arm, field=field), self.assertRaises((ValueError, AssertionError)):
                k.derive(*broken, defaultdict(Counter))


if __name__ == "__main__":
    unittest.main()
