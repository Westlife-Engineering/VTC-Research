"""R110 pure synthetic examples. No real samples, files or device access."""
from copy import deepcopy
import json
import unittest

import numpy as np

import carrier_contrast as cc
import paired as p


ZERO = (0, 0, 0, 0, 0, 0)


def row(name, j, x=ZERO, *, same=False, kind="tiny", cal=False, group=None, ds="VisA"):
    role = "calibration" if cal else "A"
    pre = f"{ds}_{name}_{role}_"
    return dict(id=pre+f"{j:03d}", product=name, role=role, dataset=ds,
                group_id=pre+str(j if group is None else group), label=int(not cal and kind != "normal"),
                tiny=not cal and kind == "tiny", branch="LH"[j%2], same_layout=same,
                **dict(zip(("qR", "qM", "d0R", "d0M", "d1R", "d1M"), x, strict=True)))


def cal(name, x=ZERO):
    return [row(name, j, x, cal=True) for j in range(20)]


def one(table, **keys):
    result, = [r for r in table if all(r[k] == v for k, v in keys.items())]
    return result


def contrast(out, kind="tiny", donor="D0", mode="own"):
    return one(out["contrasts"], kind=kind, donor=donor, mode=mode)


def cross(out, kind="tiny", donor="D0", mode="own", policy="own", branch="*", same="*"):
    return one(out["transitions"], kind=kind, donor=donor, mode=mode, q_policy=policy,
               branch=branch, same_layout=same)


class CarrierTest(unittest.TestCase):
    def test_full_grid(self):
        # D0 traverses every pairing, D1 matches Q exactly.
        pairs = [(1, 0), (0, 1), (0, 0)]
        data = cal("p")+[row("p", 3*i+j, q+d+q)
                         for i, q in enumerate(pairs) for j, d in enumerate(pairs)]
        before = deepcopy(data)
        out = cc.evaluate(iter(data), reps=50)
        self.assertEqual(data, before)
        self.assertEqual(out, cc.evaluate(reversed(data), reps=50))
        json.dumps(out, allow_nan=False)
        for name in cc.TABLES:
            self.assertTrue(all(list(r) == list(out[name][0]) for r in out[name]))
        u = cross(out)
        for a in cc.EVENTS:
            for b in cc.EVENTS:
                self.assertEqual(u[a+"_"+b], 1)
        self.assertEqual((u["n"], u["q_rescued"], u["q_lost"], u["q_tied"]), (9, 3, 3, 3))
        self.assertEqual((u["both_rescue"], u["both_loss"], u["both_reverse_loss"]), (1, 1, 0))
        self.assertEqual(cross(out, donor="D1")["rescue_rescue"], 3)
        self.assertEqual(cross(out, branch="L")["n"]+cross(out, branch="H")["n"], 9)
        self.assertEqual(cross(out, same=True)["n"], 0)
        self.assertEqual(contrast(out)["delta"], 0.)
        self.assertEqual(contrast(out, kind="anomaly")["n"], 9)
        self.assertEqual(contrast(out, kind="normal")["valid"], 0)
        self.assertIsNone(contrast(out, kind="normal")["delta"])

    def test_same_layout_pure_threshold_flip(self):
        # All evaluation R/M scores identical. Only calibration can generate flips.
        data = cal("p", (-1, 0, -1, 0, 0, -1))+[
            row("p", 0, same=True), row("p", 1, same=True, kind="normal"),
            row("p", 2, same=True, kind="other")]
        out = cc.evaluate(data, reps=20)
        t = contrast(out, donor="D1")
        self.assertEqual((t["q"], t["d"], t["delta"], t["unit"]), (100., -100., 200., "pp"))
        n = contrast(out, kind="normal", donor="D1")
        self.assertEqual((n["delta"], n["fav_delta"], n["fav_delta_lo"]), (200., -200., -200.))
        self.assertEqual(contrast(out, mode="score", donor="D1")["delta"], 0.)
        self.assertEqual(contrast(out, mode="common_M", donor="D1")["delta"], 0.)
        self.assertEqual(contrast(out, mode="q_cuts", donor="D1")["delta"], 0.)
        self.assertEqual(cross(out, same=True, donor="D1")["rescue_loss"], 1)
        self.assertEqual(cross(out, same=True, donor="D1", kind="normal")["loss_rescue"], 1)
        self.assertEqual(cross(out, same=True, mode="q_cuts")["both_rescue"], 1)
        common = cross(out, mode="common_M", kind="anomaly")
        self.assertEqual((common["rescue_tie"], common["own_match_rescue"], common["retained_rescue"]),
                         (2, 2, 0))
        self.assertEqual(cross(out, mode="common_M", policy="common_M")["tie_tie"], 1)
        self.assertEqual(one(out["thresholds"], content="D1")["m_ties"], 20)

    def test_weighting_and_leave_one(self):
        data = cal("x")+cal("y")+[row("x", j, (1, 0, 0, 1, 0, 1)) for j in range(3)]
        data.append(row("y", 0, (0, 1, 0, 0, 0, 0)))
        out = cc.evaluate(data, reps=32)
        self.assertEqual(contrast(out)["delta"], 125.)
        self.assertEqual(contrast(out, mode="score")["delta"], 1.25)
        self.assertEqual(contrast(out, mode="score")["unit"], "score")
        r = one(out["leave_product"], removed="x", kind="tiny", donor="D0", mode="own")
        self.assertTrue(r["reversal"])
        self.assertEqual((r["n"], r["delta"]), (1, -100.))
        self.assertEqual(cross(out)["both_reverse_rescue"], 3)
        self.assertIsNone(contrast(out, mode="q_cuts")["valid"])

    def test_paired_expansion(self):
        a = [row("x", j, (19+j%2, 17+j, 20-j, j+16, j, 0), group=max(j, 1)) for j in range(6)]
        c = [row("x", j, (j, 20-j, 20-j, j, 0, 0), group=max(j, 1), cal=True) for j in range(21)]
        out = cc.evaluate(a+c)
        e, f = [np.random.default_rng(seed) for seed in np.random.SeedSequence(42).spawn(2)]
        wa, wc = p.weights(a, e)[0][:p.BASE], p.weights(c, f)[0][:p.BASE]
        alarm, score = [], []
        for u, v in zip(wa, wc):
            rows = [r for r, n in zip(a, u) for _ in range(n)]
            cal_draw = [r for r, n in zip(c, v) for _ in range(n)]
            k = len(cal_draw)-len(cal_draw)//20-1
            est, raw = 0., 0.
            for sign, key in ((1, "qR"), (-1, "qM"), (-1, "d0R"), (1, "d0M")):
                t = sorted(r[key] for r in cal_draw)[k]
                est += sign*sum(r[key] > t for r in rows)
                raw += sign*sum(r[key] for r in rows)
            alarm.append(100*est/len(rows))
            score.append(raw/len(rows))
        for mode, values in (("own", alarm), ("score", score)):
            r = contrast(out, mode=mode)
            self.assertEqual(r["valid"], 2000)
            np.testing.assert_allclose([r["delta"], r["delta_lo"], r["delta_hi"]],
                [values[0], *np.percentile(values[1:], (2.5, 97.5))], rtol=0, atol=1e-10)

    def test_invalid_inputs(self):
        c = cal("x")
        a = row("x", 0, same=True)
        for change in (dict(d0R=.1), dict(qM=.01), dict(d1M=3), dict(role="unseen"),
                       dict(branch="none"), dict(same_layout=1), dict(d1R=float("nan")),
                       dict(group_id=c[0]["group_id"]), dict(id=c[0]["id"]), dict(product="y")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                cc.evaluate(c+[dict(a, **change)], reps=4)
        with self.assertRaises(ValueError):
            cc.evaluate([dict(c[0], label=1), *c[1:], a], reps=4)


if __name__ == "__main__":
    unittest.main()
