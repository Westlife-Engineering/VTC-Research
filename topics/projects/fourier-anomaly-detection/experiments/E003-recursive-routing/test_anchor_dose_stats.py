"""Synthetic matched doses, counterexamples, and an explicit paired CI calculation."""
from copy import deepcopy
import json
import unittest

import numpy as np

import anchor_dose_stats as ad
import anchor_mix_stats as am
import paired
from test_anchor_mix_stats import image, get
from test_propagation_stats import cal, example


def sample(product, j, flip=False, **kwargs):
    r = image(product, j, **kwargs)
    for s in r["swaps"]:
        s["dose"] = None
        if s["status"] != "ok":
            continue
        h = s["hits"]["R"]
        q = (r["base"]["R"], s["control_scores"]["R"]["common"], s["treated_scores"]["R"]["common"])
        levels = {"T": (1., 3., -2.), "t": (0., -1., 1.), "C": (0., -2., 2.), "c": (1., 1., 0.)}
        s["dose"] = {}
        for a in levels:
            row = levels[a.swapcase() if flip else a] if h else q
            if h == 96:
                row = (row[0],)*3
            for b, v in zip("QCT", row, strict=True):
                s["dose"][a+b] = v
        s["dose_energy"] = (dict(T=11., t=9., C=10., c=10., nominal=10.)
                            if h else dict.fromkeys(("T", "t", "C", "c", "nominal"), 0.))
    return r


def energy(out, anchor, group="hit"):
    row, = [r for r in out["energy"] if r["donor"] == 0 and r["anchor"] == anchor and r["group"] == group]
    return row


class Dose(unittest.TestCase):
    def test_same_anchor_baselines_and_alarm_signs(self):
        data = cal("a")+[sample("a", 0), sample("a", 1, fail=True), sample("a", 2, hits=(0, 0, 1))]
        saved = deepcopy(data)
        out = ad.analyze(data, reps=17)
        self.assertEqual(data, saved)
        self.assertEqual(tuple(out), ad.TABLES)
        json.dumps(out, allow_nan=False)
        for table in out.values():
            self.assertTrue(all(list(r) == list(table[0]) for r in table))
        for r in data:
            r["swaps"].reverse()
        self.assertEqual(out, ad.analyze(data[::-1], reps=17))
        # Raw net, control shift, treated shift, and the same three alarm contrasts at cut 0.
        targets = {"Q": (2, 1, -1, 1, 0, -1), "T": (5, 2, -3, 1, 0, -1),
                   "t": (-2, -1, 1, -1, 0, 1), "C": (-4, -2, 2, -1, 0, 1),
                   "c": (1, 0, -1, 1, 0, -1), "T-Q": (3, 1, -2, 0, 0, 0),
                   "T-C": (9, 4, -5, 2, 0, -2), "t-c": (-3, -1, 2, -2, 0, 2),
                   "T-t": (7, 3, -4, 2, 0, -2), "C-c": (-5, -2, 3, -2, 0, 2),
                   "interaction": (12, 5, -7, 4, 0, -4)}
        self.assertEqual(tuple(targets), ad.COMPONENTS)
        for name, target in targets.items():
            r = get(out, name)
            self.assertEqual((r["n"], r["used"], r["insufficient_controls"]), (2, 1, 1))
            self.assertEqual((r["score"], r["control_shift"], r["treated_shift"], r["alarm_net"],
                              r["control_alarm_shift_pp"]/100, r["treated_alarm_shift_pp"]/100), target)
            self.assertEqual(get(out, name, "all")["used"], 2)
            if name not in ad.ANCHORS:
                z = get(out, name, "no_hit", "groups")
                self.assertEqual((z["score"], z["treated_shift"], z["alarm_pp"]), (0., 0., 0.))
                self.assertIsNone(z["treated_loss"])
        self.assertEqual(get(out, "T", table="groups")["treated_loss"], 1)
        self.assertEqual(get(out, "t", table="groups")["treated_gain"], 1)
        z = get(out, "interaction", table="groups")
        self.assertEqual((z["alarm_up"], z["positive_with_decline"], z["alarm_net"]), (1, 1, 4))
        self.assertIsNone(z["control_gain"])

    def test_energy_and_reversal(self):
        a = sample("a", 0, branch="L", energy=(1., 1.))
        b = sample("b", 0, flip=True)
        for s in b["swaps"]:
            s["dose_energy"] = dict(T=3., t=5., C=3., c=4., nominal=4.)
        data = cal("a")+cal("b")+cal("n")+[a, sample("a", 1), b, example("n", 0, "normal")]
        out = ad.analyze(data, reps=11)
        e = energy(out, "T")
        self.assertEqual((e["actual_sum"], e["nominal_sum"], e["above_nominal"], e["below_nominal"]),
                         (25, 24, 2, 1))
        self.assertAlmostEqual(e["relative_bias"], 1/24)
        self.assertAlmostEqual(e["relative_abs"], 3/24)
        self.assertAlmostEqual(e["mean_relative_bias"], (.2-.25)/3)
        self.assertAlmostEqual(e["mean_abs_relative"], .45/3)
        self.assertAlmostEqual(e["max_abs_relative"], .25)
        for name, n in (("hit_forward_larger", 2), ("hit_forward_other", 1),
                        ("hit_reverse_larger", 1), ("hit_reverse_other", 2),
                        ("hit_treated_larger", 2), ("hit_not_treated_larger", 1),
                        ("hit_L", 1), ("hit_H", 2)):
            self.assertEqual(get(out, "T-C", name, "groups")["used"], n)
        r = get(out, "interaction", table="groups")
        self.assertEqual((r["score_up"], r["score_down"], r["treated_down"], r["treated_up"]), (2, 1, 2, 1))
        v = get(out, "interaction", table="leave_one", omitted="a")
        self.assertEqual((v["score"], v["treated_shift"], v["score_reversed"], v["treated_shift_reversed"]),
                         (-12., 7., 1, 1))
        self.assertEqual(get(out, "T-C", table="leave_one", omitted="n")["used"], 3)

    def test_D137j_and_paired_expansion(self):
        c = [example("p", j, "cal", group=max(1, j), scores=(v, v, v))
             for j, v in enumerate([-2.]*18+[-1., 0., 1.])]
        a = [sample("p", j, flip=j == 2, group=j//2, fail=j >= 4,
                    hits=(0, 0, 2) if j == 3 else (2, 0, 2)) for j in range(6)]
        a.append(example("p", 6, "normal"))
        out, original = ad.analyze(c+a), am.analyze(c+a)
        for table in am.TABLES:
            current = [v for v in out[table] if v["component"] == "Q" and v["group"] in am.GROUPS]
            self.assertEqual(current, [v for v in original[table] if v["component"] == "Q"])
        ra, rc = [np.random.default_rng(s) for s in np.random.SeedSequence(42).spawn(2)]
        wa = paired.weights(a, ra)[0][:paired.BASE]
        wc = paired.weights(c, rc)[0][:paired.BASE]
        draws = []
        for wx, wy in zip(wa, wc, strict=True):
            ordered = sorted(r["base"]["R"] for n, r in zip(wy, c) for _ in range(n))
            cut = ordered[len(ordered)-len(ordered)//20-1]
            observed = []
            for n, r in zip(wx, a, strict=True):
                if not r["tiny"]:
                    continue
                s = r["swaps"][0]
                if not s["hits"]["R"] or s["status"] != "ok":
                    continue
                values = []
                for f in (float, lambda z: 100*int(z > cut)):
                    v = {k: f(x) for k, x in s["dose"].items()}
                    diff = {b: v["T"+b]-v["C"+b]-v["t"+b]+v["c"+b] for b in "QCT"}
                    values.extend((diff["C"]-diff["T"], diff["T"]-diff["Q"]))
                observed.extend([values]*n)
            self.assertEqual(len(observed), 2*wx[0]+wx[2])
            if observed:
                draws.append(np.mean(observed, axis=0))
        row = get(out, "interaction")
        self.assertTrue(0 < row["valid"] == len(draws)-1 < paired.REPS)
        fields = ("score", "treated_shift", "alarm_pp", "treated_alarm_shift_pp")
        np.testing.assert_allclose([row[k] for k in fields], draws[0])
        for edge, v in zip(("lo", "hi"), np.percentile(draws[1:], [2.5, 97.5], axis=0)):
            keys = [("alarm" if k == "alarm_pp" else k)+"_"+edge for k in fields]
            np.testing.assert_allclose([row[k] for k in keys], v, atol=1e-12)

    def test_empty_and_invalid(self):
        for r in (sample("a", 0, fail=True), example("a", 0, "normal"), sample("a", 0, hits=(0, 0, 1))):
            out = ad.analyze(cal("a")+[r], reps=3)
            x = get(out, "T-C")
            self.assertEqual((x["used"], x["valid"], x["score"], x["alarm_hi"]), (0, 0, None, None))
            self.assertIsNone(energy(out, "T", "all")["relative_bias"])
            self.assertIsNone(get(out, "T", table="leave_one", omitted="a")["treated_shift_reversed"])
            json.dumps(out, allow_nan=False)
        r = sample("p", 0, hits=(96, 0, 96))
        out = ad.analyze(cal("p")+[r], reps=2)
        self.assertEqual(get(out, "T")["score"], 0.)
        for h, field, change in ((0, "dose", {"tT": -9.}), (0, "dose_energy", {"nominal": 1.}),
                                 (2, "dose_energy", {"t": -1.}), (2, "dose_energy", {"c": 0.}),
                                 (2, "dose", {"CQ": float("nan")}), (2, "dose", {"qT": 7.}),
                                 (96, "dose", {"CT": 99.})):
            bad = sample("p", 0, hits=(h, 0, max(2, h)))
            bad["swaps"][1][field].update(change)
            with self.assertRaises(ValueError):
                ad.analyze(cal("p")+[bad], reps=2)
        for fail, dose in ((True, {}), (False, None)):
            bad = sample("p", 0, fail=fail)
            bad["swaps"][0]["dose"] = dose
            with self.assertRaises(ValueError):
                ad.analyze(cal("p")+[bad], reps=2)


if __name__ == "__main__":
    unittest.main()
