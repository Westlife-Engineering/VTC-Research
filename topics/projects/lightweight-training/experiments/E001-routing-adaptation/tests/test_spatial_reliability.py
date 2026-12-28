import json
import os
import unittest

import numpy as np
import torch

from lt import spatial_reliability as sr


class Reliability(unittest.TestCase):
    def test_continuous(self):
        for a in ([1,1,0,-1],[0]*4):
            self.assertEqual(sr.continuous(a),dict(gap=0.,angle=0.))
        x=np.array([.25,0,0,0])
        self.assertAlmostEqual(sr.continuous(x)["angle"],1.)
        self.assertAlmostEqual(sr.continuous(x)["gap"],.5)
        x=np.random.default_rng(8).normal(size=(120,4))
        for name,val in sr.continuous(x).items():
            np.testing.assert_allclose(sr.continuous(2+x[:,::-1])[name],val,atol=1e-12)
            self.assertTrue(((val>=0)&(val<=1)).all())
        np.testing.assert_allclose(sr.continuous(3*x)["angle"],sr.continuous(x)["angle"])
        for bad in ([1,2,3],[0,1,2,np.nan]):
            with self.assertRaises(ValueError):
                sr.continuous(bad)
        with self.assertRaises(ValueError):
            sr.config("alarm")

    def test_risk_and_ties(self):
        z=np.array([3.,2.,2.,1.])
        np.testing.assert_equal(sr.acceptance(z,.5),[1,.5,.5,0])
        bins=sr.alarm_bins(z)
        self.assertEqual(bins[1],bins[2])
        m=sr.populations(np.array([0,2,3,1]),np.array([0,1,-1,-1]),
                         np.array(["visible","visible","normal","invisible"]))
        v=sr.risk(z,m,.5)
        self.assertEqual((v["cost1"],v["cost2"],v["precision"]),(0.,-3.125,.5))
        self.assertEqual(v["rate_invisible"],0.)
        with self.assertRaises(ValueError):
            sr.populations(np.array([1]),np.array([1]),np.array(["normal"]))

    def test_product_resampling(self):
        z=np.array([4.,2.,2.,3.,5.,4.])[:,None]
        p=np.array([0,0,1,1,2,2])
        pos=np.arange(6)%2==0
        weights=np.array([[1,1,1],[0,2,1],[1,0,2]])
        n,e=sr.ranks(z,pos,~pos,p,weights)
        self.assertEqual(n,9)
        for j,w in enumerate(weights):
            a,b=np.repeat(z[pos,0],w),np.repeat(z[~pos,0],w)
            expected=np.mean([(x>y)+.5*(x==y) for x in a for y in b])
            self.assertAlmostEqual(e[j,0],expected)
        n,e=sr.ranks(z,pos,~pos,p,weights,p,same_product=True)
        self.assertEqual(n,3)
        np.testing.assert_allclose(e[:,0],[2/3,1/3,1])
        with self.assertRaises(ValueError):
            sr.ranks(z,pos,pos&~pos,p,weights)

    @unittest.skipUnless(os.environ.get("W2_CACHE_TEST")=="1","local locked warm cache")
    def test_real_read_only(self):
        from lt.routes import Routes
        from lt.routes_map_extract import load
        self.assertEqual(os.environ.get("CUDA_VISIBLE_DEVICES"),"")
        row=sr.w1._panel(["warm"])[0]
        q,qid,qsha=load(row["view_id"],row["image_sha256"])
        r,rid,rsha=load(row["support_view_ids"][0],row["support_sha256s"][0])
        root=sr.PATH.parent
        w=json.loads((root/"warm-inputs.jsonl").read_text().splitlines()[0])
        self.assertEqual((qid,qsha,rid,rsha),(w["query"],w["qsha"],w["ref"],w["rsha"]))
        pair=Routes(q,[r])
        with np.load(root/"warm.npz") as frozen:
            for k in (64,16):
                slot=pair.route("wide",k)
                before=slot["meta"].copy()
                idx=slot["idx"].clone()
                self.assertEqual(idx.tolist(),w[f"idx{k}"])
                head=sr.w1.load_head(sr.PATH,sr.HEAD,k,"shape_q")
                expected=sr.w1._apply({n:frozen[n+str(k)][0] for n in ("shape","q")},"shape_q",head[2])
                scores,_=sr.w1.readout(pair,slot,"shape_q",head)
                np.testing.assert_allclose(scores,expected,rtol=0,atol=1e-6)
                for name in sr.CANDIDATES:
                    value=sr.coefficient(pair,slot,name)
                    self.assertAlmostEqual(value,sr.continuous(expected)[name],delta=1e-6)
                    self.assertEqual(value,sr.continuous(scores)[name])
                    self.assertEqual(sr.config(name)["head_sha256"],sr.HEAD)
                self.assertTrue(torch.equal(idx,slot["idx"]))
                self.assertEqual(before,slot["meta"])
                with self.assertRaises(ValueError):
                    sr.coefficient(pair,dict(slot,meta=dict(name="other")),"gap")


if __name__=="__main__":
    unittest.main()
