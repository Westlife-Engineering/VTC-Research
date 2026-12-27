"""D128. Exact offsets, placebo effects on each side, and the prespecified guard."""
from fractions import Fraction
import math
import unittest

import numpy as np

import prior_protocol as s


class PriorProtocol(unittest.TestCase):
    def test_int_keys_distinguish_rounded_ties(self):
        self.assertEqual(1., 1.+2.**-54)
        low, high = s.ordinal([0., 1., 1., -0.], 2.**-54)
        self.assertGreater(high[1], low[1])
        self.assertEqual(low[0], low[3])
        self.assertEqual(high[1], high[2])
        np.testing.assert_array_equal(*s.ordinal([0., 1., 1., -0.], 0.))
        a,b = s.ordinal([0., 1., -1.], -1.)
        self.assertEqual(a[0], b[1])

    def test_sites_exact_against_independent_sort(self):
        n=20
        x=np.array([0., .2, .3, -.6, .8]*4 + [.8, .9, 1., .3, 2., -1.])
        y=np.array([1,1,1,0,0,0],bool)
        tiny=np.array([1,0,0,0,0,0],bool)
        gates=np.array([([False]*16 + [True]*4 + [False,False,True,True,False,True]),
                        ([True,False,False,False,False]*4 + [True,True,False,False,True,False]),
                        ([False,True,False,False,False]*4 + [False,True,False,False,True,True])])
        raw=x[n:]>sorted(x[:n])[18]
        fields,distance=s.paths(x,n,gates,y,tiny,raw,y)
        shift=Fraction(math.log(16.5/4.5))
        def alarms(g):
            v=[Fraction(float(u))+(shift if h else 0) for u,h in zip(x,g)]
            cut=sorted(v[:n])[18]
            return np.array([u>cut for u in v[n:]])
        real=alarms(gates[0])
        self.assertEqual(distance,(sum(real!=y),sum(real!=raw)))
        for site in s.SITES:
            for i,g in enumerate(gates):
                trial=g.copy()
                if site=="A":
                    trial[:n]=gates[0,:n]
                if site=="calibration":
                    trial[n:]=gates[0,n:]
                swap=alarms(trial)
                for tag,mask in (("tiny",tiny),("normal",~y),("abnormal",y)):
                    good=real==y
                    diff=(swap!=real)&mask
                    want=[sum(swap&mask),sum(good&diff),sum(~good&diff)]
                    self.assertEqual(want,fields[site,tag][i].tolist())
        gates[-1,0]=True
        with self.assertRaises(ValueError):
            s.paths(x,n,gates,y,tiny,raw,y)

    def test_identical_group_moves_as_upper_bound(self):
        items=[]
        for d,b in (("VisA","x"),("VisA","y"),("MVTec","y")):
            for role in ("A","calibration"):
                for i,group in enumerate((0,0,1,1,2)):
                    label=int(role=="A" and i in (0,1,3))
                    uid=d+b+role
                    items.append(dict(dataset=d,product=b,role=role,id=uid+str(i),group_id=uid+str(group),
                        label=label,tiny=bool(label and i==0),branch="H" if i in (1,2) else "L",
                        ag_random_16=float(i),uniform=float(-i),r69_mad=float(i+label*6)))
        placebo=s.oracle.evaluate(items,draws=9)
        counts={(d,k):dict(fp=0,tp=0,tiny_tp=0) for d in s.SETS for k in s.EXPOSURE}
        records,summary,dist=s.shuffles(items[::-1],counts,9,42,lambda:None)
        self.assertEqual(len(summary),36)
        self.assertEqual(len(dist),4)
        moved={(r["dataset"],r["draw"]):(r["changed_A"],r["changed_cal"])
               for r in placebo["draws"] if r["gate"]=="shuffle"}
        for z in records:
            if z["site"]=="both":
                self.assertEqual(moved[z["dataset"],z["draw"]],(z["changed_A"],z["changed_cal"]))

    def test_guard_inclusive_exact_pp(self):
        b=dict(tiny_tp=40,tiny=50,tp=90,positive=100,fp=4,normal=100)
        a=dict(b,tiny_tp=39,tp=88,fp=5)
        self.assertTrue(s.guard(a,b))
        for bad in (dict(a,tiny_tp=38),dict(a,tp=87),dict(a,fp=6),dict(a,normal=101)):
            self.assertFalse(s.guard(bad,b))
        q={(d,k):dict(b) for d in s.SETS for k in (*s.SCORE,*s.NEW)}
        for d in s.SETS:
            q[d,s.NEW[0]]["tiny_tp"]+=1
        upper={d:dict(min_mismatch=1,min_cost=0,feasible=1,max_tiny=41) for d in s.SETS}
        rows=s.admission(q,{(d,k):(1,1) for d in s.SETS for k in s.EXPOSURE},upper)
        for z in rows:
            self.assertEqual(z["points"],z["arm"]==s.NEW[0])
