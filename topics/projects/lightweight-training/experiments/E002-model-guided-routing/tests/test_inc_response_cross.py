"""Independent finite-population replication of V3 product draws."""
import unittest

import numpy as np

from e002 import inc_response_cross as c


class Cross(unittest.TestCase):
    def test_moments(self):
        g = np.array([0,0,0,1,1,1,3,3,3])
        w = np.array([[1,1,1,1],[2,1,0,1],[0,2,0,2],[0,0,0,4]],float)
        x = np.random.default_rng(999).normal(size=(4,len(g)))+np.cumsum(np.ones((4,1)),axis=0)*g
        r = c.moments(g,w,*x)
        for j,q in enumerate(w):
            f = np.repeat(np.arange(len(g)),q[g].astype(int))
            h = g[f]
            z = x[:,f].copy()
            for k in set(h):
                z[:,h==k] -= z[:,h==k].mean(axis=1)[:,None]
            a,b,y,t = z
            corr = lambda u,v:np.corrcoef(u,v)[0,1]
            self.assertAlmostEqual(r["rawdiff_to_ad"][j],corr(a-b,y))
            self.assertAlmostEqual(r["stddiff_to_qwen"][j],corr(a/a.std()-b/b.std(),t))
            self.assertAlmostEqual(r["qwen_to_ad_minus_own"][j],corr(b,y)-corr(b,t))
            self.assertAlmostEqual(r["own_diff"][j],corr(a,y)-corr(b,t))

    def test_empty(self):
        g = np.array([0,0,1,1])
        w = np.array([[1,1],[0,2],[2,0]],float)
        val = np.array([0.,1.,2.,3.])
        r = c.moments(g,w,val,val,val,np.ones(4))
        self.assertTrue(np.isnan(r["qwen_to_ad_minus_own"]).all())
        self.assertTrue(np.isnan(r["rawdiff_to_ad"]).all())
        self.assertEqual(c.item({},"q",r["qwen_to_ad_minus_own"])["draws"],0)

    def test_orientation(self):
        rows = [dict(pair_id="i",model=m,support=s,tap=h,product="p",batch="b",camera="c",same_p="1",
                     code="QS",bin="tiny",Tv=1.,Tn=2.,Pv=1.,Pn=2.,delta=0.,W=.5,E_D=0.,E_rank=0.,E_yes=0.)
                for m in c.v.MODELS for s in c.v.SUPPORTS for h in c.v.TAPS]
        c.index(rows)
        with self.assertRaises(ValueError):
            c.index(rows[:-1])
        rows[1]["E_D"]=1.
        with self.assertRaises(ValueError):
            c.index(rows)
        rows[1]["E_D"]=0.
        rows[1]["W"]=0.
        with self.assertRaises(ValueError):
            c.index(rows)


if __name__=="__main__":
    unittest.main()
