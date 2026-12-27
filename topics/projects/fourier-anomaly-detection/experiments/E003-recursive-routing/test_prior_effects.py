"""Synthetic D128 checks. No study inputs or run directories."""
from fractions import Fraction
import io
import json
import math
import unittest

import numpy as np

import paired as p
import prior_effects as pe


def sample(i, side, score, *, ds="d", product="p", role="A", y=0, tiny=False):
    name = f"{ds}:{product}:{role}:{i}"
    return dict(id=name, group_id=name, dataset=ds, product=product, role=role, label=y,
                tiny=tiny, branch=side, **{a:float(score) for a in pe.BASE})


def fixture():
    rng = np.random.default_rng(319)
    rows = []
    for ds in ("y", "x"):
        for product in ("b", "a"):
            for role, n in (("A", 16), ("calibration", 22)):
                for i in range(n):
                    y = int(role == "A" and i >= 5)
                    r = sample(i, "LH"[i%2], 0., ds=ds, product=product, role=role,
                               y=y, tiny=bool(y and i < 10))
                    r.update(zip(pe.BASE, rng.integers(-4, 6 if role=="A" else 5, size=5).astype(float)))
                    if i == 1:
                        r["group_id"] = rows[-1]["group_id"]
                    rows.append(r)
    return rows


def lookup(table, **filters):
    row, = [r for r in table if all(r[k] == v for k, v in filters.items())]
    return row


class PriorTest(unittest.TestCase):
    def test_original_arms_exact_paired(self):
        rows = fixture()
        calls = []
        out = pe.evaluate(reversed(rows), stop=lambda: calls.append(1))
        self.assertEqual(len(calls), 4)
        self.assertEqual(tuple(out), pe.TABLES)
        self.assertEqual(len(out["pairs"]), 3*30*3)
        json.dumps(out, allow_nan=False)
        arms = list(pe.BASE)
        pred = {a:{r["id"]: r[a] if r["role"]=="calibration" else
                   (r[a], r["branch"], None, None, None) for r in rows} for a in arms}
        summary, details = p.quality({r["id"]:r for r in rows}, pred,
            dict(arms=arms, pairs=[[pe.R69, pe.AG]]), io.StringIO())
        for part in [summary, *details["products"]]:
            product = part.get("product")
            for r in part["quality"]:
                key = dict(dataset=r["dataset"], arm=r["arm"])
                if product is not None:
                    actual = lookup(out["products"], product=product, **key)
                    ref = part["thresholds"][r["arm"]]["point"]
                    self.assertEqual(actual["cut"], ref)
                    self.assertEqual(float.fromhex(actual["cut_hex"]), ref)
                else:
                    actual = lookup(out["quality"], **key)
                for m, num, den in zip(pe.METRICS, ("tiny_tp","tp","fp"), ("tiny","positive","normal")):
                    self.assertEqual(actual[num], r["numerator"][m])
                    self.assertEqual(actual[den], r["denominator"][m])
                    for key, val in r[m].items():
                        self.assertEqual(actual[m+"_"+key], val)
        for table, expected in (("pairs", summary["pairs"]), ("leave_product", details["leave_product"])):
            for r in expected:
                key = {k:r[k] for k in ("dataset","candidate","reference","removed") if k in r}
                for m in pe.METRICS:
                    actual = lookup(out[table], metric=m, **key)
                    if table == "leave_product":
                        self.assertEqual(actual["point"], r[m])
                    else:
                        for field, value in r[m].items():
                            self.assertEqual(actual[field], value)
                        for field, value in r.get("transitions", {}).get(m, {}).items():
                            self.assertEqual(actual[field], value)
                        if r["dataset"] == "equal":
                            self.assertIsNone(actual["rescued"])

    def test_independent_exact_calibration(self):
        # Explicitly repeat groups, including a double group (0 and 1), and recompute
        # the weighted cutoff from sorted Fraction scores instead of integer keys.
        x = np.array([0., .5, 1., .5, -.5, .5, 0., -.5, 1., 1., -1., 4.])
        high = np.array([1,0,1,0,0,1,0,0,1,0,1,0], bool)
        wc = np.array([[1,1,1,1,1], [0,0,0,2,2], [0,0,4,0,0],
                       [2,2,2,0,0], [1,1,0,1,2]], np.int32)
        original = p.thresholds(x[:5], wc)
        for factor in (1., -.5, -1., .5, 0.):
            shifts = []
            answers, frozen, lex = [], [], []
            for w in wc:
                obs = np.repeat(np.arange(5), w)
                h = int(high[obs].sum())
                d = math.log((len(obs)-h+.5)/(h+.5))*factor
                shifts.append(d)
                vals = [Fraction(float(z)) + (Fraction(d) if b else 0) for z,b in zip(x, high)]
                keys = [(bool(b), float(z)) for z,b in zip(x, high)]
                pos = math.ceil(19*len(obs)/20)-1
                def cut(values):
                    return sorted(values[i] for i in obs)[pos]
                answers.append([v > cut(vals) for v in vals[5:]])
                frozen.append([v > cut(x) for v in vals[5:]])
                lex.append([v > cut(keys) for v in keys[5:]])
                if len(answers) == 1:
                    first = cut(vals)
            actual, fixed, info = pe._additive(x, high, wc, np.array(shifts), original)
            np.testing.assert_array_equal(actual, answers)
            np.testing.assert_array_equal(fixed, frozen)
            self.assertEqual(Fraction(info["cut_exact"]), first)
            np.testing.assert_array_equal(pe._lex(x, high, wc)[0], lex)

    def test_ties_and_strict_boundary(self):
        # A one-tick difference must survive a shift that would round both H scores to 1.
        tiny = float(np.nextafter(np.float32(0.), np.float32(1.)))
        x = np.array([0., 1., 0., tiny, 1., 2.])
        high = np.array([1,0,1,1,0,0], bool)
        calls, _, info = pe._additive(x, high, np.ones((1,2), np.int32),
                                     np.array([1.]), np.array([1.]))
        self.assertEqual(info["cal_equal"], 2)
        self.assertEqual(calls.tolist(), [[False, True, False, True]])
        # n=20 cutoff is the 19th, tied L observations remain negative.
        x = np.array([1.]*19+[-20., 1., 2., -1000.])
        high = np.array([False]*19+[True,False,False,True])
        wc = np.ones((1,20), np.int32)
        calls, info = pe._lex(x, high, wc)
        self.assertEqual((info["cut_branch"], info["cut_raw"], info["cal_over"]), ("L", 1., 1))
        self.assertIsNone(info["cut"])
        self.assertEqual(calls.tolist(), [[False,True,True]])

    def test_rescue_direction_and_parent_threshold(self):
        rows = [sample(i, "L", 0., role="calibration") for i in range(3)]
        rows += [sample(3,"H",-1., role="calibration"), sample(4,"H",-.2),
                 sample(5,"H",-.2, y=1, tiny=True), sample(6,"L",.2, y=1)]
        out = pe.evaluate(rows)
        self.assertEqual(out["fits"][0]["delta"], math.log(3.5/1.5))
        for m, diff, rescue, loss in (("tiny_recall",100.,1,0), ("recall",50.,1,0), ("fpr",100.,0,1)):
            pair = lookup(out["pairs"], candidate="ag_prior", reference=pe.AG, metric=m)
            for prefix in ("", "fixed_"):
                self.assertEqual(pair[prefix+"point"], diff)
                self.assertEqual(pair[prefix+"rescued_H"], rescue)
                self.assertEqual(pair[prefix+"lost_H"], loss)
                self.assertEqual(pair[prefix+"rescued_L"]+pair[prefix+"lost_L"], 0)
                self.assertEqual(pair[prefix+"valid"], 2000)
        self.assertTrue(all(r["fixed_point"] is None for r in out["pairs"] if r["candidate"] == pe.LEX))
        empty = pe.evaluate(rows[:3]+rows[4:5])
        self.assertEqual(empty["fits"][0]["empty_h"], 2000)
        self.assertEqual(empty["fits"][0]["delta"], math.log(7.))
        self.assertEqual(empty["quality"][0]["tiny_recall_valid"], 0)
        self.assertIsNone(empty["quality"][0]["tiny_recall_point"])
        json.dumps(empty, allow_nan=False)

    def test_refit_every_draw(self):
        # 0/1 sampled H -> additive raises the H query above the L cutoff.
        # 2/3 -> no alarm. At 4, both H scores move together below the original line.
        cal = [sample(i, "L", 0., role="calibration") for i in range(3)]
        cal.append(sample(3, "H", -1., role="calibration"))
        q = [sample(4, "H", -.2, y=1, tiny=True)]
        out = {name:[] for name in pe.TABLES}
        a, b = np.random.SeedSequence(42).spawn(2)
        u = pe._product(dict(dataset="d", product="p"), q, cal,
                        np.random.default_rng(a), np.random.default_rng(b), out)
        h = (np.random.default_rng(b).integers(4, size=(2000,4)) == 3).sum(1)
        self.assertEqual(out["fits"][0]["empty_h"], int((h==0).sum()))
        self.assertEqual(out["fits"][0]["empty_l"], int((h==4).sum()))
        num = u["num"][1:, :, 0]
        np.testing.assert_array_equal(num[:, pe.INDEX[pe.AG]], h == 4)
        np.testing.assert_array_equal(num[:, pe.INDEX["ag_prior"]], (h <= 1) | (h == 4))
        np.testing.assert_array_equal(num[:, pe.FIXED["ag_prior"]], h <= 1)

    def test_input_refusal(self):
        c, q = sample(0,"L",1.,role="calibration"), sample(1,"L",1.)
        for bad in ([c], [c,c,q], [c,dict(q,group_id=c["group_id"])], [dict(c,label=1),q],
                    [c,dict(q,branch="unknown")], [c,dict(q,uniform=float("inf"))],
                    [c,dict(q,role="other")], [c,dict(q,tiny=True)]):
            with self.assertRaises(ValueError):
                pe.evaluate(bad)


if __name__ == "__main__":
    unittest.main()
