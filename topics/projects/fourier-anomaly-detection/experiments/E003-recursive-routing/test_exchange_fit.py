"""Synthetic G38 tests with independent query, layer statistics and risk statistics."""
from collections import Counter, defaultdict
from copy import deepcopy
from types import SimpleNamespace
import unittest

import numpy as np

import exchange_fit as ex
from test_layer_drop import fixture, sample


class Exchange(unittest.TestCase):
    def test_design(self):
        self.assertEqual(len(set(ex.ARMS)), 8)
        self.assertEqual(ex.arm("full", "full"), "e17_p_no_mean")
        self.assertEqual(ex.arm("full", "full", "j"), "c18_p_j")
        for m in ex.MODES:
            self.assertEqual(ex.arm(m, m), f"r22_{m}_no_mean")
            self.assertEqual(ex.arm(m, m, "j"), f"r38_{m}_j")
        for q, f in ex.CROSS:
            name = ex.arm(q, f)
            self.assertEqual(ex.SPECS[name], (q, f, "ub"))
            self.assertEqual(set(ex.comparisons(name)), {ex.MOTHERS["ub"], ex.arm(q,q), ex.arm(f,f)})
        for q, f, h in (("whole", "full", "ub"), ("cycle", "typical", "ub"), ("full", "typical", "j")):
            with self.assertRaises(ValueError):
                ex.arm(q, f, h)

    def test_exchange_entire_fit(self):
        # Equal cells make the two-peak statistic the common cell value.
        data, fits, reference = {}, {}, {}
        for i, key in enumerate(("full", *ex.MODES), 1):
            x = np.full((4, 576), i/4, dtype=np.float32)
            x[0] = 0
            data[key] = x
            loc = np.array([0., i/16, i/16, i/16]).reshape(1, 4, 1)
            step = np.array([1., i/8, i/8, i/8]).reshape(1, 4, 1)
            norm = dict(layers=(loc, step))
            stats = {k: dict(mad=(np.array([i/32]), np.array([i/5]))) for k in ("pkb", "no_mean")}
            fits[key] = norm, stats
            reference[key] = i
        for name, high, signals, stamp, action in ex.decisions(data, fits):
            q, f, h = ex.SPECS[name]
            u, v = reference[q], reference[f]
            expected = (0.75 * (u/4 - v/16) / (v/8) - v/32) / (v/5) / ex.g.old.MAD_TO_SD
            self.assertAlmostEqual(signals["gate_value"], expected, places=12)
            self.assertEqual(high, expected >= ex.g.old.RISK_THRESHOLD)
            self.assertEqual(action, ex.ld.HIGH[h] if high else ex.bi.LOW)
            self.assertEqual(stamp, ex.g.sha_array(data[q]))


class Replay(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)
        normal = self.rng.random((12, 4, 576), dtype=np.float32)
        self.parent = ex.ld.learn(normal)[0]
        self.fits = {"full": ex.rg.fit(normal)[0]}
        for m in ex.MODES:
            x = normal.copy()
            x[:, 1:] = self.rng.random((12, 3, 576), dtype=np.float32)
            self.fits[m] = ex.rg.fit(x)[0]

    def make(self, i):
        item = sample(i)
        # All reduced maps point in the opposite direction to the full bank.
        data = {"full": np.full((4, 576), 2. if i else 0., np.float32)}
        for m in ex.MODES:
            data[m] = np.full((4, 576), 0. if i else 2., np.float32)
            data[m][0] = data["full"][0]
        original, binary, traj, low, _, g15, g17, g18 = fixture(item, data["full"], self.parent)
        old = {}
        for m in ex.MODES:
            x = data[m]
            for k, (flag, value) in ex.rg.score(x, self.fits[m]).items():
                a = ex.rg.named("G22", m, k)
                old[a] = ex.rg.decision(flag, value, a, k, x, original)
        return item, data, self.parent, self.fits, (original, binary, traj, low, g15, g17, g18, old)

    def test_replay_sources_and_directions(self):
        totals = defaultdict(Counter)
        for i in (0, 3):
            args = self.make(i)
            original, _, trajectory, _, _, _, _, old = args[-1]
            rows = list(ex.derive(*args, totals))
            self.assertEqual([r["arm"] for r in rows], ex.ARMS)
            for row in rows:
                q, f, h = ex.SPECS[row["arm"]]
                self.assertEqual((row["query_mode"], row["fit_mode"]), (q, f))
                self.assertEqual(row["maps_sha"], ex.g.sha_array(args[1][q]))
                high = row["branch"] == "H"
                if h == "j":
                    diagonal = old[ex.arm(q, q)]
                    self.assertEqual(row["branch"], diagonal["branch"])
                    self.assertEqual(row["signals"], diagonal["signals"])
                action = ex.ld.HIGH[h] if high else ex.bi.LOW
                physical = action == ex.dm.jd.JOINT
                src = (trajectory if physical else original)[action]
                self.assertEqual(row["action_source"], "R12" if physical else "R01")
                self.assertTrue(all(row[k] == src[k] for k in ex.bi.SOURCE))
        records = list(ex.dispatch(totals, 2))
        self.assertEqual(len(records), 2 * sum(len(ex.comparisons(a)) for a in ex.ARMS))
        for row in records:
            q, f, h = ex.SPECS[row["arm"]]
            if h != "j":
                continue
            if row["parent"] == ex.MOTHERS[h]:
                self.assertEqual(row["to_high"], int(row["role"] == "A"))
                self.assertEqual(row["to_low"], int(row["role"] == "calibration"))
            else:
                self.assertEqual(row["changed"], 0)
        totals.pop(next(iter(totals)))
        with self.assertRaises(ValueError):
            list(ex.dispatch(totals, 2))

    def test_reject_source_drift(self):
        args = self.make(0)
        for idx, arm, field in ((7, ex.arm("typical", "typical"), "maps_sha"),
                                (7, "r22_cycle_pkb", "order"), (7, "r22_whole_no_mean", "score"),
                                (6, "c18_p_j", "readout_arm"), (5, "e17_p_no_mean", "position_hash")):
            bad = deepcopy(args)
            bad[-1][idx][arm][field] = "wrong"
            with self.subTest(arm=arm), self.assertRaises(ValueError):
                list(ex.derive(*bad, defaultdict(Counter)))
        args[1]["extreme"][1, 0] = .75
        with self.assertRaises(ValueError):
            list(ex.derive(*args, defaultdict(Counter)))

    def test_whole_uses_physical_map_and_bound_prompt(self):
        item = sample()
        sid = item["id"]
        sim = self.rng.random((4, ex.maps.WIDTH), dtype=np.float32)
        full = ex.maps.expand(sim)
        witness = ex.maps.middle_only(sim, [0])
        raw = self.rng.random(ex.rv.SHAPE, dtype=np.float32)
        raw[:4] = witness
        raw[1, 0] += 1.e-6
        signature = {k: "sig" for k in ex.g.SIGNATURE}
        base = dict(signature, maps_sha=ex.g.sha_array(full))
        entry = dict(id=sid, image=item["sha256"], signature=signature, file="file")
        common = dict(id=sid, image=item["sha256"], n=4, role=item["role"], key=ex.product(item),
                      signature=ex.st.digest(signature), support_index=None, visual="sig")
        meta = dict(common, cached=entry["file"], maps=base["maps_sha"])
        checks = [dict(checks=0, peak=0., changed=0) for _ in range(3)]
        record = dict(common, query=["d"*64]*3, merger=ex.g.sha_array(raw[0]), checks=checks,
                      row_counts=ex.rv.mem.sizes(4, [0], None))
        q09 = SimpleNamespace(index={sid: meta}, read=lambda item, full: dict(maxima=sim))
        q22 = SimpleNamespace(index={sid: record}, read=lambda item: raw)
        args = item, q09, q22, dict(n=4, whole=[0]), entry, base
        data, (n, peak) = ex.inputs(*args)
        self.assertEqual(n, 1)
        self.assertLess(peak, 1.e-5)
        np.testing.assert_array_equal(data["whole"], raw[:4])
        record["signature"] = "wrong"
        with self.assertRaises(AssertionError):
            ex.inputs(*args)
        record.update(common)
        raw[1, 0] += .01
        with self.assertRaises(AssertionError):
            ex.inputs(*args)


if __name__ == "__main__":
    unittest.main()
