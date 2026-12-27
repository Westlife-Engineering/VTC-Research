"""Synthetic R137 score grids and explicit paired resampling."""
from copy import deepcopy
import json
import unittest

import numpy as np

import anchor_mix_stats as am
import paired
import propagation_stats as ps
from test_propagation_stats import cal, example, find


def image(product, j, values=(-4., 1., 2., 0.), energy=(3., 1.), **kwargs):
    r = example(product, j, **kwargs)
    for s in r["swaps"]:
        s["mix"] = None
        if s["status"] != "ok":
            continue
        t, c = s["treated_scores"]["R"], s["control_scores"]["R"]
        tt, tc, ct, cc = values
        te, ce = energy
        if not s["hits"]["R"]:
            tt = ct = t["common"]
            tc = cc = c["common"]
            te = ce = 0.
        if s["hits"]["R"] == 96:
            tt = tc = t["local"]
            ct = cc = c["local"]
        s["mix"] = dict(TT=tt, TC=tc, CT=ct, CC=cc, treated_energy=te, control_energy=ce)
    return r


def get(out, component, group="hit", table="effects", **filters):
    return find(out[table], component=component, group=group, **filters)


class AnchorMix(unittest.TestCase):
    def test_directions_and_strict_threshold(self):
        data = cal("p")+[image("p", 0), image("p", 1, fail=True), image("p", 2, hits=(0, 0, 2))]
        before = deepcopy(data)
        out = am.analyze(data, reps=19)
        self.assertEqual(data, before)
        self.assertEqual(tuple(out), am.TABLES)
        json.dumps(out, allow_nan=False)
        for table in out.values():
            self.assertTrue(all(list(row) == list(table[0]) for row in table))
        for r in data:
            r["swaps"].reverse()
        self.assertEqual(out, am.analyze(data[::-1], reps=19))
        # R score levels in order (original, control, treated) are
        # Q=(1,2,0), T=(-1,1,-4), C=(1,0,2). Zero is a threshold tie.
        expected = {"Q": (2, 1, -1, 100, 0, -100), "T": (5, 2, -3, 100, 100, 0),
                    "C": (-2, -1, 1, -100, -100, 0), "T-Q": (3, 1, -2, 0, 100, 100),
                    "T-C": (7, 3, -4, 200, 200, 0), "C-Q": (-4, -2, 2, -200, -100, 100)}
        for name, values in expected.items():
            r = get(out, name)
            self.assertEqual((r["n"], r["used"], r["ok"], r["insufficient_controls"]), (2, 1, 1, 1))
            self.assertEqual(tuple(r[k] for k in ("score", "control_shift", "treated_shift", "alarm_pp",
                                                  "control_alarm_shift_pp", "treated_alarm_shift_pp")), values)
            self.assertEqual(get(out, name, "all")["used"], 2)
            if name not in am.ANCHORS:
                u = get(out, name, "no_hit", "groups")
                self.assertEqual((u["score"], u["treated_shift"], u["alarm_pp"]), (0., 0., 0.))
                self.assertIsNone(u["treated_loss"])
        t, c = (get(out, a, table="groups") for a in ("T", "C"))
        self.assertEqual((t["control_gain"], t["treated_loss"], c["control_loss"], c["treated_loss"]),
                         (1, 0, 1, 0))
        q = get(out, "T-C", table="groups")
        self.assertEqual((q["alarm_net"], q["alarm_up"], q["positive_with_decline"]), (2, 1, 1))
        self.assertIsNone(q["control_gain"])

    def test_counterexamples_and_omission(self):
        data = cal("a")+cal("b")+cal("none")+[
            image("a", 0), image("a", 1, branch="L"),
            image("a", 2, (0., 5., 2., 0.), energy=(1., 1.)),
            image("b", 0, (-1., 0., -1., 0.), energy=(1., 2.)),
            example("none", 0, "normal")]
        out = am.analyze(data, reps=17)
        r = get(out, "T-Q", table="groups")
        self.assertEqual((r["score_up"], r["positive_with_decline"], r["positive_without_decline"]), (3, 2, 1))
        self.assertEqual((r["score"], r["treated_shift"]), (2., -.25))
        for group, n in (("hit_L", 1), ("hit_H", 3), ("hit_treated_larger", 2), ("hit_not_treated_larger", 2)):
            self.assertEqual(get(out, "T-Q", group, "groups")["used"], n)
        v = get(out, "T-Q", table="leave_one", omitted="a")
        self.assertEqual((v["score"], v["treated_shift"], v["score_reversed"], v["treated_shift_reversed"]),
                         (-1., 1., 1, 1))
        self.assertEqual(get(out, "T-Q", table="leave_one", omitted="none")["used"], 4)

    def test_paired_expansion_and_D114j(self):
        c = [example("p", j, "cal", group=max(1, j), scores=(v, v, v))
             for j, v in enumerate([-2.]*18+[-1., 0., 1.])]
        a = [image("p", j, (float(j), 1., -2., float(2-j)), group=j//2, fail=j >= 4,
                   hits=(0, 0, 2) if j == 3 else (2, 0, 2)) for j in range(6)]
        a.append(example("p", 6, "normal"))
        out, original = am.analyze(c+a), ps.analyze(c+a)
        for donor in (0, 1):
            for table in ("effects", "leave_one"):
                r = get(out, "Q", "all", table, donor=donor)
                old = find(original[table], component="common", donor=donor)
                for key in r.keys() & old.keys() - {"component"}:
                    self.assertEqual(r[key], old[key], key)
        ra, rc = [np.random.default_rng(s) for s in np.random.SeedSequence(42).spawn(2)]
        wa = paired.weights(a, ra)[0][:paired.BASE]
        wc = paired.weights(c, rc)[0][:paired.BASE]
        values = []
        for wx, wy in zip(wa, wc, strict=True):
            ordered = sorted(r["base"]["R"] for n, r in zip(wy, c) for _ in range(n))
            cut = ordered[len(ordered)-len(ordered)//20-1]
            used = [r for n, r in zip(wx, a) if r["tiny"] and r["swaps"][0]["status"] == "ok"
                    and r["swaps"][0]["hits"]["R"] for _ in range(n)]
            self.assertEqual(len(used), 2*wx[0]+wx[2])
            if used:
                observed = []
                for r in used:
                    s = r["swaps"][0]
                    t, ctrl, mix = s["treated_scores"]["R"], s["control_scores"]["R"], s["mix"]
                    row = []
                    for f in (float, lambda z: 100*int(z > cut)):
                        tq = f(mix["TC"])-f(mix["TT"])-f(ctrl["common"])+f(t["common"])
                        shift = f(mix["TT"])-f(t["local"])-f(t["common"])+f(r["base"]["R"])
                        row.extend((tq, shift))
                    observed.append(row)
                values.append(np.mean(observed, axis=0))
        result = get(out, "T-Q")
        self.assertTrue(0 < result["valid"] == len(values)-1 < paired.REPS)
        fields = ("score", "treated_shift", "alarm_pp", "treated_alarm_shift_pp")
        np.testing.assert_allclose([result[k] for k in fields], values[0])
        for edge, v in zip(("lo", "hi"), np.percentile(values[1:], [2.5, 97.5], axis=0)):
            keys = [("alarm" if k == "alarm_pp" else k)+"_"+edge for k in fields]
            np.testing.assert_allclose([result[k] for k in keys], v, atol=1e-12)

    def test_empty_support_and_invalid_inputs(self):
        for r in (image("a", 0, hits=(0, 0, 1)), image("a", 0, fail=True), example("a", 0, "normal")):
            out = am.analyze(cal("a")+[r], reps=4)
            x = get(out, "T-C")
            self.assertEqual((x["used"], x["valid"], x["score"], x["alarm_hi"]), (0, 0, None, None))
            self.assertIsNone(get(out, "T-Q", table="leave_one", omitted="a")["treated_shift_reversed"])
            json.dumps(out, allow_nan=False)
        r = image("p", 0, hits=(96, 0, 96))
        out = am.analyze(cal("p")+[r], reps=3)
        self.assertEqual(get(out, "T")["score"], 0.)
        self.assertEqual(get(out, "T")["used"], 1)
        for h, changes in ((0, dict(TC=-5.)), (0, dict(treated_energy=1.)), (2, dict(CT=float("nan"))),
                           (2, dict(control_energy=-1.)), (96, dict(CC=-20.))):
            bad = image("p", 0, hits=(h, 0, max(2, h)))
            bad["swaps"][0]["mix"].update(changes)
            with self.assertRaises(ValueError):
                am.analyze(cal("p")+[bad], reps=3)
        for fail, mix in ((True, {}), (False, None)):
            bad = image("p", 1, fail=fail)
            bad["swaps"][1]["mix"] = mix
            with self.assertRaises(ValueError):
                am.analyze(cal("p")+[bad], reps=2)


if __name__ == "__main__":
    unittest.main()
