"""Synthetic CPU checks for V6 cohort integrity and paired inference."""
from itertools import product
import unittest

import numpy as np

from e002 import inc_influence_stats as v


def fixture(n=16,excluded=1):
    scores, cases = [], []
    for i,s in product(range(n),v.v2.SUPPORTS):
        ok = i < n-excluded
        p = dict(pair_id=f"{i:03}",product=str(i//4),camera="c",batch="b",support=s,
                 code="QS" if i%3 else "z",bin="tiny" if i%4 else "other",same_p="0")
        x = (i%4+1)/5
        if ok:
            for m in ("ad","qwen"):
                cases.append(dict(**p,model=m,tap="z",Tv=np.exp(x),Tn=1.,Pv=1.,Pn=1.,
                                  delta=x,E_D=x if m=="ad" else -x))
        for arm,joint in v.ARMS.items():
            signal,donor,tap = arm.split(".")
            hit = int(arm == v.MAIN)
            row = dict(**p,signal=signal,donor=donor,tap=tap,eligible=str(int(ok)),
                       hit1=hit,area1=hit*.2,hit3=1,area3=.3)
            for prefix in ("","J"):
                d = x if hit and not prefix else -x
                for k,num in zip(v.CELLS,(np.exp(d),1.,1.,1.)):
                    row[prefix+k] = num if ok and (not prefix or joint) else ""
            scores.append(row)
    return scores,cases


def select(tabs,metric,vs="",arm=v.MAIN,s="R1"):
    rows = [r for tab in ("main","corr") for r in tabs[tab] if
            (r["support"],r["stratum"],r["arm"],r["vs"],r["metric"]) == (s,"all",arm,vs,metric)]
    assert len(rows)==1
    return rows[0]


class Influence(unittest.TestCase):
    def test_alignment(self):
        scores,cases = fixture(4)
        v.index(reversed(scores),cases+[dict(tap="h16")])
        for a,b in ((scores[:-1],cases),(scores+scores[:1],cases),(scores,cases[1:]),
                    (scores,cases+cases[:1]),(scores,[dict(cases[0],bin="drift")]+cases[1:])):
            with self.assertRaises(ValueError):
                v.index(a,b)
        for k,x in (("Tv",-1),("Tv",np.inf),("hit1",2),("eligible","0")):
            with self.assertRaises(ValueError):
                v.index([dict(scores[0],**{k:x})]+scores[1:],cases)

    def test_ratio_orientation(self):
        raw = np.array([[4,3,2,1],[3,6,.5,2],[2,4,1,2],[2,1,1,0]],float)
        z = v.strength(raw)
        np.testing.assert_allclose(z["delta"],[np.log(2/3),np.log(2),0,np.nan])
        np.testing.assert_equal(z["W"],[0,1,.5,np.nan])
        np.testing.assert_equal(z["T"],[1,0,0,1])
        np.testing.assert_equal(z["P"],[1,0,0,1])

    def test_product_draws(self):
        g = np.array([0,0,1,1,1,2,2])
        w = np.array([[1,1,1],[2,1,0],[0,1,2]])
        a = np.array([11,12,-12,-11,-11,100,102.])
        x = np.column_stack((a,a**2))
        y = np.column_stack(([4,5,8,6,3,2,3],np.full(7,.3)))
        r,per = v.correlations(g,w,x,y)
        self.assertTrue(np.isnan(r[:,:,1]).all())
        self.assertAlmostEqual(per[0,0,0],1.)
        expected = []
        for draw in w:
            data = []
            for i,k in enumerate(draw):
                t = np.column_stack((x,y[:,0]))[g==i]
                data.extend([t-t.mean(axis=0)]*k)
            expected.append(np.corrcoef(np.vstack(data).T)[:2,2])
        np.testing.assert_allclose(r[:,:,0],expected)

    def test_direction_and_gates(self):
        ids,pairs,rows = v.index(*fixture())
        out = v.analyze(ids,pairs,rows,draws=15)
        both = out["decision"][-1]
        self.assertTrue(both["localization_relation"] and both["source_relation"])
        loc = select(out,"hit1",v.MASS)
        self.assertEqual((loc["n"],loc["gain"],loc["arm_only"],loc["neither"]),(16,16,16,0))
        self.assertEqual(select(out,"W")["n"],15)
        self.assertAlmostEqual(select(out,"ad_E_D",v.MASS)["lo"],2.)
        self.assertAlmostEqual(select(out,"qwen_E_D")["value"],-1.)
        self.assertAlmostEqual(select(out,"ad_E_D",v.MAIN,v.JOINT+v.MAIN)["value"],-2.)
        self.assertEqual(len(out["cases"]),32)

        # Lose just the marginal control on R2. Missing ratios must not affect localization.
        arms = rows["R2"][0]
        arms[v.RELATION[0]] = arms[v.MAIN]
        arms[v.MASS]["delta"][0] = np.nan
        out = v.analyze(ids,pairs,rows,draws=15)
        both = out["decision"][-1]
        self.assertTrue(both["localization"] and both["ad_corr"])
        self.assertFalse(both["localization_relation"] or both["source"])
        gap = select(out,"ad_E_D",v.MASS,s="R2")
        self.assertEqual((gap["n"],gap["missing"]),(14,1))
        self.assertAlmostEqual(gap["value"],2.)

    def test_absent_ratio(self):
        scores,cases = fixture()
        for r in scores:
            if r["eligible"] == "1" and r["signal"] == "kv" and r["support"] == "R1":
                r["Pn"] = 0.
        out = v.analyze(*v.index(scores,cases),draws=5)
        self.assertEqual(select(out,"T")["n"],15)
        self.assertEqual(select(out,"W")["missing"],15)
        self.assertEqual(select(out,"ad_E_D")["value"],"")
        self.assertFalse(out["decision"][-1]["source"])
        self.assertTrue(out["decision"][-1]["localization"])


if __name__ == "__main__":
    unittest.main()
