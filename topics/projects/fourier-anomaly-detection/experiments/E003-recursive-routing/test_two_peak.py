"""Synthetic, CPU-only tests of G64. No registered data or cached evidence."""
from collections import Counter
from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import numpy as np

import two_peak as tp
from test_joint_diagnostics import sample, prediction, toy


def fixture(rec, q, cut, reuse):
    # The query is identically 0 (L) or 2 (H). Use distinct same-image sources.
    base, merger, trajectory = toy(rec, changed=not reuse)
    original = {"A192":base}
    for j, name in enumerate(("ag", "fg", tp.bi.LOW, tp.bi.HIGH)):
        original[name] = prediction(rec, name, [*range(191), 200+j])
    original["ag"]["r"] = .5
    high = bool(q.max())
    score = 2. if high else 0.
    signature = tp.g.sha_array(q)
    parent = dict(merger, branch="U" if high else "L", signals={"PKB0131":score})
    original[tp.g.MERGER] = parent
    original[tp.g.P61] = dict(parent, arm=tp.g.P61, maps_sha=signature)

    def source(name, signals, joint=False):
        action = (tp.jd.JOINT if joint else tp.bi.HIGH) if high else tp.bi.LOW
        raw = (trajectory if action == tp.jd.JOINT else original)[action]
        return dict(tp.bi.copy_action(raw, name, high, action, signals), maps_sha=signature)

    binary = {a: source(a, {"PKB0131":score}) for a in ("b6_"+b+"_bin" for b in tp.sw.GATES)}
    cuts = {"c18_p_j":dict(source("c18_p_j", {"gate_value":score}, True), gate_arm="e17_p_no_mean")}
    affine = {a:source(a, {"pool":score, "cut":1.}) for a in ("r60_rpb","r60_rpn")}
    affine["r60_uen"] = source("r60_uen", {"pool":float(q.max())*64, "cut":cut*8})
    return original, binary, trajectory, cuts, affine


class TwoPeak(unittest.TestCase):
    def setUp(self):
        self.d = np.random.default_rng(64).random((12,4,576), dtype=np.float32)

    def test_affine_identity_and_independent_median(self):
        for n in (12, 32):
            x = np.random.default_rng(n).random((n,4,576), dtype=np.float32)
            models = tp.learn(x)
            fit = tp.af.fit(x)
            prev = tp.af.pools(x, fit["ratio"])["r60_uen"]
            np.testing.assert_array_equal(tp.peaks(x, tp.KEEP["all"])*8, prev)
            for key in ("median","mad","cut"):
                self.assertEqual(models["all"][key]*8, fit["arms"]["r60_uen"][key])
            for drop, indices in tp.KEEP.items():
                y = np.sort(x[:, indices].astype(float).sum(axis=1), axis=-1)
                expected = y[:, -1]+y[:, -2]
                np.testing.assert_array_equal(tp.peaks(x, indices), expected)
                center = np.median(expected)
                mad = np.median(np.abs(expected-center))
                self.assertEqual(models[drop]["cut"], center+1.255*1.4826*mad)
                self.assertEqual(models[drop]["roles"]["support"]["n"], n)
            json.dumps(models, allow_nan=False)

    def test_peak_ties_and_deleted_layer(self):
        q = np.zeros((4,576), np.float32)
        q[0,1:3] = 2.
        q[3,0] = 1.
        self.assertEqual(tp.peaks(q, tp.KEEP["all"]), 4.)
        result = tp.learn(self.d)
        for i, drop in enumerate(("no8","no16","no24"), 1):
            x = self.d.copy()
            x[:,i] = 2.
            changed = tp.learn(x)
            for key in ("median","mad","cut","cut32","loo_sha"):
                self.assertEqual(changed[drop][key], result[drop][key])
            np.testing.assert_array_equal(tp.peaks(x, tp.KEEP[drop]), tp.peaks(self.d, tp.KEEP[drop]))

    def test_precision_and_threshold(self):
        # Tiny increments deliberately disappear from a sequential FP32 sum.
        q = np.zeros((4,576), np.float32)
        q[0,0] = 1.
        q[1:,0] = 2.**-25
        exact = tp.peaks(q, tp.KEEP["all"])
        rounded = tp.peaks(q, tp.KEEP["all"], single=True)
        self.assertEqual(exact, 1.+3*2.**-25)
        self.assertEqual(rounded, 1.)
        self.assertEqual((exact.dtype, rounded.dtype), (np.float64, np.float32))
        cut = 1.+2.**-25
        a = np.array([1., exact, cut])
        b = np.ones(3, np.float32)
        flags = tp.boundaries(a,b,cut)
        np.testing.assert_array_equal(flags["main"], [False,True,True])
        np.testing.assert_array_equal(flags["query32"], [False]*3)
        np.testing.assert_array_equal(flags["cut32"], [True]*3)
        np.testing.assert_array_equal(flags["both32"], [True]*3)
        stats = Counter()
        tp.observe(stats, a, b, cut, ~flags["main"])
        self.assertEqual((stats["up_from_all"], stats["down_from_all"]), (2,1))
        self.assertEqual((stats["query32_down"],stats["cut32_up"],stats["both32_up"]), (2,1,1))
        self.assertEqual(stats["equal_cut"], 1)
        self.assertEqual(stats["min_abs_margin"], 0.)

    def test_action_pairs_and_source(self):
        for high, reuse, i in ((False,False,3), (True,False,0), (True,True,1)):
            rec = sample(i)
            q = np.full((4,576), 2. if high else 0., np.float32)
            gates = tp.learn(self.d)
            group = fixture(rec, q, gates["all"]["cut"], reuse)
            out = list(tp.derive(rec, q, gates, *group))
            self.assertEqual([v["arm"] for v in out], tp.ARMS)
            for row in out:
                drop, h = tp.SPECS[row["arm"]]
                self.assertEqual(row["branch"], "H" if high else "L")
                self.assertEqual(row["action"], tp.HIGH[h] if high else tp.bi.LOW)
                owner = "R12" if high and h == "j" else "R01"
                self.assertEqual(row["action_source"], owner)
                self.assertEqual(row["readout_source"], "R01" if reuse else owner)
                self.assertEqual(row["maps_sha"], tp.g.sha_array(q[list(tp.KEEP[drop])]))
                self.assertEqual(gates[drop]["roles"][rec["role"]]["n"], 1)
            json.dumps(out, allow_nan=False)

    def test_detect_evidence_drift(self):
        rec = sample()
        q = np.full((4,576), 2., np.float32)
        gates = tp.learn(self.d)
        group = fixture(rec, q, gates["all"]["cut"], False)
        for i, name, key in ((4,"r60_uen","order"),(4,"r60_uen","signals"),(4,"r60_rpn","selected"),
                             (3,"c18_p_j","position_hash"),(2,tp.jd.JOINT,"readout_arm"),
                             (1,"b6_p_bin","yes"),(0,"A192","visual_hash")):
            forged = deepcopy(group)
            forged[i][name][key] = group[i][name][key] + 1.0 if key == "yes" else "different"
            with self.subTest(arm=name, field=key), self.assertRaises(ValueError):
                list(tp.derive(rec, q, gates, *forged))

    def test_r12_order_and_duplicates(self):
        ids = {k:{"id":k} for k in "ab"}
        specs = {k:[(i, k+i) for i in ("ba" if k=="R12" else "ab")] for k in tp.PRED}
        with patch.object(tp.ld, "stream", side_effect=lambda s, _: iter(s)):
            for rec, blocks in tp.aligned(ids, specs):
                self.assertEqual(blocks, tuple(k+rec["id"] for k in tp.PRED))
            specs["R12"].append(specs["R12"][0])
            with self.assertRaises(ValueError):
                list(tp.aligned(ids, specs))

    def test_bad_fields(self):
        for d in (self.d[:11], self.d.astype(float), self.d[:,:,:-1], np.zeros_like(self.d)):
            with self.assertRaises(ValueError):
                tp.learn(d)
        for bad in (np.inf,np.nan,-.001,2.1):
            x = self.d.copy()
            x[0,1,5] = bad
            with self.assertRaises(ValueError):
                tp.learn(x)
        with self.assertRaises(ValueError):
            tp.boundaries(1., 1., np.nan)


if __name__ == "__main__":
    unittest.main()
