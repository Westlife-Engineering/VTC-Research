"""Synthetic G87 checks for field ownership, counterfactuals and old arm identity."""
from copy import deepcopy
import json
import unittest

import numpy as np

import pin_factor as pf
from stage_pin_factor import contrasts
from test_alignment_gate import witnesses


def sample(value):
    item, full, orig, binary, affine, old, cut = witnesses(value)
    x = pf.fields(full, full.copy())
    z = pf.measure(x)
    gates = {name: dict(cut=1.) for name in pf.SPECS}
    gates[pf.pg.FULL]["cut"] = cut
    no16 = pf.pg.BASE["b"]
    gates[no16]["cut"] = old[no16]["signals"]["cut"]
    oldfit = {name: gates.get(name, dict(cut=1.)) for name in pf.pg.ARMS}
    c84 = {v["arm"]: v for v in pf.pg.derive(full, z["ff"], oldfit, orig)}
    name = pf.arm("tt", "full")
    flag = bool(value)
    action = pf.bi.HIGH if flag else pf.bi.LOW
    r = pf.bi.copy_action(orig[action], name, flag, action, dict(pool=64.*value, cut=8.))
    r["maps_sha"] = pf.g.sha_array(full)
    blocks = [orig, binary, affine, old, {name: r}, c84]
    return item, x, z, gates, blocks, oldfit


class TestPinFactor(unittest.TestCase):
    def test_field_ownership_and_counterexample(self):
        full = np.zeros((4, 576), np.float32)
        full[0, :2] = 1.
        full[2, :2] = 1.
        typical = full.copy()
        typical[1, 2] = 1.25
        typical[3, 3] = 1.25
        typical[2, :2] = 1.5
        x = pf.fields(full, typical)
        z = pf.measure(x)
        val = pf.values(z)
        for key in pf.GROUPS:
            self.assertEqual(z[key]["b"]["nominees"], [0, 1] if key[0] == "f" else [2, 3])
            self.assertEqual(z[key]["b"]["final"], [0, 1])
            self.assertEqual(val[pf.arm(key, "full")], 4. if key[1] == "f" else 5.)
            self.assertEqual(val[pf.arm(key, "pin")],
                             val[pf.arm(key, "full")] if key[0] == "f" else 2.5)
        # Even an elementwise increase of all maps need not increase the pinned score.
        parts = pf.decompose(x, z)
        gates = {a: dict(cut=3.) for a in pf.SPECS}
        new, old = pf.arm("tt", "pin"), pf.arm("ff", "pin")
        gates[new]["cut"] = 2.5
        r = pf.change(parts, z, gates, new, old)
        self.assertEqual((r["base_on_old"], r["d16_on_old"], r["reselect"]), (0., 1., -2.5))
        self.assertEqual((r["fixed_down"], r["refit_up"], r["canceled"]), (1, 1, 1))
        self.assertEqual((r["nominee_common"], r["full_common"], r["used_common"]), (0, 2, 0))
        self.assertEqual(r["score_delta"], -1.5)
        typical[0, 1] = .5
        with self.assertRaises(ValueError):
            pf.fields(full, typical)
        x["ft"][3, 0] = 2.
        with self.assertRaises(ValueError):
            pf.measure(x)

    def test_fit_uses_the_same_loo_units_as_g66_and_g84(self):
        rng = np.random.default_rng(87)
        for n in (12, 32):
            f = rng.random((n, 4, 576), dtype=np.float32)
            t = rng.random((n, 4, 576), dtype=np.float32)
            t[:, 0] = f[:, 0]
            zs = [pf.measure(pf.fields(a, b)) for a, b in zip(f, t, strict=True)]
            gates = pf.fit(zs)
            prior = pf.pg.fit([z["ff"] for z in zs])
            check = {"full": pf.sg.fit(f), "typical": pf.sg.fit(t)}
            pf.check_fit(gates, prior, check)
            self.assertEqual(len(gates), 12)
            for i in ("ft", "tf"):
                for mode in pf.MODES:
                    arr = np.array([z[i]["b"]["values"][mode] for z in zs])
                    self.assertEqual(gates[pf.arm(i, mode)]["cut"], pf.sg.spread.cut(arr, False))
            check["typical"]["rules"]["uen"]["mad"]["cut"] /= 8
            with self.assertRaises(ValueError):
                pf.check_fit(gates, prior, check)
            with self.assertRaises(ValueError):
                pf.fit([zs[0]]*n)

    def test_old_inputs_new_readouts_and_summaries(self):
        stats = pf.Diagnostics()
        for value in (0., 2.):
            args = sample(value)
            rec, x, z, gates, blocks, _ = args
            pf.validate(*args)
            rows = list(pf.derive(x, z, gates, blocks[0]))
            self.assertEqual([r["arm"] for r in rows], pf.ARMS)
            for r in rows:
                action = pf.bi.HIGH if value else pf.bi.LOW
                self.assertEqual(r["action"], action)
                self.assertTrue(all(r[k] == blocks[0][action][k] for k in pf.bi.SOURCE))
                self.assertEqual(r["nominees"], [0, 1])
                if r["mode"] in ("pin", "shift"):
                    self.assertEqual(r["supplement_ids"], [[0, 1]] if r["mode"] == "pin" else [[288, 289]])
                json.dumps(r, allow_nan=False)
            for i, name, field in ((3, pf.pg.FULL, "order"), (4, pf.arm("tt", "full"), "signals"),
                                   (5, pf.arm("ff", "shift"), "supplement_sha"),
                                   (5, pf.arm("ff", "pin"), "readout_arm")):
                bad = deepcopy(args)
                bad[4][i][name][field] = "wrong"
                with self.subTest(name=name), self.assertRaises(ValueError):
                    pf.validate(*bad)
            stats.observe(rec, x, z, gates)
        geometry, dispatch, changes = list(stats.geometry()), list(stats.dispatch()), list(stats.contrasts())
        self.assertEqual((len(geometry), len(dispatch), len(changes)), (8, 24, 2*len(pf.comparisons())))
        self.assertTrue(all(r["high"] == 1 and r["n"] == 2 for r in dispatch))
        self.assertTrue(all(r["used_common"] == 4 and not r["up"] for r in changes))

    def test_design_has_six_distinct_faces(self):
        self.assertEqual(pf.ARMS, ["r87_ft_full", "r87_ft_pin", "r87_tf_full", "r87_tf_pin",
                                   "r87_tt_pin", "r87_t_base", "r87_tt_shift"])
        self.assertFalse(set(pf.ARMS) & set(pf.OLD.values()))
        pairs, facts = contrasts()
        self.assertEqual(len(pf.comparisons()), 44)
        self.assertEqual(len(facts), 6)
        self.assertEqual(len({frozenset(q) for q in facts.values()}), 6)
        self.assertEqual(len(set(pairs)), len(pairs))
        for cell in pf.CUBE:
            self.assertEqual(sum(pf.DESIGN[cell] in face for face in facts.values()), 3)
        pf.paired.design(dict(arms=sorted({x for p in pairs for x in p}),
                              pairs=[list(p) for p in pairs], factorials=facts))


if __name__ == "__main__":
    unittest.main()
