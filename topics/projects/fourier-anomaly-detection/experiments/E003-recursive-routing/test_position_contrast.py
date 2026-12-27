"""Synthetic CPU checks. No study registration, evidence store or model calls."""
from collections import Counter
from copy import deepcopy
import unittest

import numpy as np

import position_contrast as pc
from test_layer_drop import fixture, sample


class Templates(unittest.TestCase):
    def test_hand_medians_query_and_shift(self):
        w = np.zeros((2, 3, 576), np.float32)
        w[0, 0, :288] = .5
        w[1, 0, :288] = 1.5
        w[:, 1] = 2
        w[1, 2] = 1
        centers = pc.templates(w)
        np.testing.assert_array_equal(centers["global"], [[.25], [2.], [.5]])
        np.testing.assert_array_equal(centers["aligned"][0, [0, 288]], [1., 0.])
        np.testing.assert_array_equal(centers["shift"][0, [0, 288]], [0., 1.])
        a = np.linspace(0., 1., 576, dtype=np.float32)
        q = np.zeros((3, 576), np.float32)
        q[0, 0], q[0, 288] = .125, 1.5
        original = q.copy()
        out = pc.fields(a, q, centers)
        self.assertEqual(tuple(out), pc.MODES)
        for x in out.values():
            self.assertEqual(x.dtype, np.float32)
            np.testing.assert_array_equal(x[0], a)
        np.testing.assert_array_equal(out["aligned"][1, [0, 288]], [.875, 1.5])
        np.testing.assert_array_equal(out["shift"][1, [0, 288]], [.125, .5])
        np.testing.assert_array_equal(out["global"][1, [0, 288]], [.125, 1.25])
        np.testing.assert_array_equal(out["raw"][1:], original)
        np.testing.assert_array_equal(q, original)

    def test_global_is_not_a_median_of_medians(self):
        w = np.zeros((3, 3, 576), np.float32)
        w[:2, :, :300] = 2
        self.assertTrue(np.all(np.median(np.median(w, axis=2), axis=0) == 2))
        self.assertTrue(np.all(pc.templates(w)["global"] == 0))

    def test_whole_image_loo(self):
        rng = np.random.default_rng(42)
        w = rng.random((5, 3, 576), dtype=np.float32)
        a = rng.random((5, 576), dtype=np.float32)
        before = w.copy()
        outputs = pc.loo(a, w)
        np.testing.assert_array_equal(w, before)
        for i in range(len(w)):
            keep = w[np.arange(len(w)) != i]
            m = np.median(keep, axis=0)
            global_m = np.array([np.median(keep[:, t]) for t in range(3)])[:, None]
            for k in pc.MODES:
                np.testing.assert_array_equal(outputs[k][i, 0], a[i])
            np.testing.assert_array_equal(outputs["aligned"][i, 1:], np.abs(w[i]-m))
            np.testing.assert_array_equal(outputs["shift"][i, 1:], np.abs(w[i]-m[:, (np.arange(576)+288)%576]))
            np.testing.assert_array_equal(outputs["global"][i, 1:], np.abs(w[i]-global_m))
            np.testing.assert_array_equal(outputs["raw"][i, 1:], w[i])
        # With two images, the held-out template is exactly the other image.
        np.testing.assert_array_equal(pc.loo(a[:2], w[:2])["aligned"][0, 1:], np.abs(w[0]-w[1]))

    def test_reject_bad_distances(self):
        a = np.ones((3, 576), np.float32)
        w = np.ones((3, 3, 576), np.float32)
        for bad in (w[:1], w[:, :2], w.astype(float), w[:, :, :-1]):
            with self.assertRaises(ValueError):
                pc.loo(a[:len(bad)], bad)
        for value in (np.inf, np.nan, -1., 2.5):
            w[1, 2, 15] = value
            with self.assertRaises(ValueError):
                pc.loo(a, w)


class Replay(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.normal = rng.random((9, 4, 576), dtype=np.float32)
        self.aux = rng.random((9, pc.maps.FIELDS, 576), dtype=np.float32)
        self.parent = pc.ld.learn(self.normal)[0]
        self.fit, self.report = pc.learn(self.normal[:, 0], self.aux)

    def make(self, i, value):
        item = sample(i)
        full = np.full((4, 576), value, np.float32)
        aux = np.full((pc.maps.FIELDS, 576), value, np.float32)
        original, binary, traj, low, _, g15, g17, g18 = fixture(item, full, self.parent)
        g10 = {}
        for arm in pc.WITNESSES.values():
            _, ids = pc.ref.LAYER_SPECS[arm]
            x = pc.ref.join(self.normal[:, 0], self.aux, ids)
            query = pc.ref.join(full[0], aux, ids)
            norm = pc.ref.estimate(x)
            g10[arm] = pc.ref.emit(arm, query, norm, original)
            report = self.report["witnesses"][arm]
            self.assertEqual(report["values"], pc.ref.as_list(norm))
            self.assertEqual(report["normal_sha"], pc.g.sha_array(x))
        return item, full, aux, self.parent, self.fit, (original, binary, traj, low, g15, g17, g18, g10)

    def test_two_routes_same_gate(self):
        self.assertEqual({k: x["center_bytes"] for k, x in self.report["modes"].items()},
                         {"aligned": 6912, "shift": 6912, "global": 12, "raw": 0})
        for i, value in ((0, 0.), (3, 2.)):
            args = self.make(i, value)
            counts = Counter()
            out = {r["arm"]: r for r in pc.derive(*args, counts)}
            self.assertEqual(list(out), pc.ARMS)
            self.assertEqual(sum(counts.values()), 8)
            original, _, trajectory, _, _, g17, g18, g10 = args[-1]
            for mode in pc.MODES:
                ub, j = [out[f"r37_{mode}_{h}"] for h in ("ub", "j")]
                for key in ("branch", "signals", "maps_sha", "parent_branch"):
                    self.assertEqual(ub[key], j[key])
                for h, row in (("ub", ub), ("j", j)):
                    self.assertEqual(row["parent_arm"], pc.MOTHERS[h])
                    self.assertEqual(row["parent_branch"], {**g17, **g18}[pc.MOTHERS[h]]["branch"])
                    act = pc.HIGH[h] if row["branch"] == "H" else pc.bi.LOW
                    owner = "R12" if act == pc.dm.jd.JOINT else "R01"
                    source = (trajectory if owner == "R12" else original)[act]
                    self.assertEqual((row["action"], row["action_source"]), (act, owner))
                    self.assertTrue(all(row[k] == source[k] for k in pc.bi.SOURCE))
            raw = out["r37_raw_ub"]
            self.assertEqual(raw["branch"], "H" if value else "L")
            self.assertEqual(raw["maps_sha"], g10["r10_p_within"]["maps_sha"])
            self.assertEqual(set(raw["signals"]), {"gate_value"})

    def test_raw_is_not_bound_to_pkb_decision(self):
        args = self.make(0, 0.)
        self.assertEqual(args[-1][-1]["r10_p_within"]["branch"], "L")
        # Perturb only no_mean's scalar center to force disagreement in this fixture.
        args[4][1]["raw"][1]["no_mean"]["mad"] = (np.array([-1.e9]), np.ones(1))
        out = {r["arm"]: r for r in pc.derive(*args, Counter())}
        self.assertEqual(out["r37_raw_ub"]["branch"], "H")
        self.assertEqual(out["r37_raw_j"]["action"], pc.dm.jd.JOINT)

    def test_reject_witness_or_parent_drift(self):
        args = self.make(0, 0.)
        for index, arm, key in ((7, "r10_p_within", "order"), (7, "r10_s_within", "signals"),
                                (6, "c18_p_j", "readout_arm"), (5, "e17_p_no_mean", "maps_sha")):
            bad = deepcopy(args)
            bad[-1][index][arm][key] = "wrong"
            with self.subTest(arm=arm), self.assertRaises(ValueError):
                list(pc.derive(*bad, Counter()))
        args[2][pc.WITHIN[0], 0] = 1.
        with self.assertRaises(ValueError):
            list(pc.derive(*args, Counter()))


if __name__ == "__main__":
    unittest.main()
