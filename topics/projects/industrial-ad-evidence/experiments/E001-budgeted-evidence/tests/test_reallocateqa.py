"""Check paired density, positions, local copies and explicit post-image bias on CPU."""
import unittest

import numpy as np
import torch

from reallocateqa.automatic import decide,costs,random_plan,plan_one
from reallocateqa.measure import corrected,pooling
from reallocateqa.plan import plan,pieces
from reallocateqa.weight import ARMS,weights


def product(x,y):
    return dict(width=140,height=140,gt_boxes=[[x,y,x+8,y+8]])


class Allocation(unittest.TestCase):
    def test_exact_objective(self):
        rng = np.random.default_rng(135)
        rows = rng.normal(size=(196,6))
        d = rng.random(196)
        fields = costs(rows,d)
        optim,params = plan_one(rows,d,"object")
        self.assertEqual(optim["random"],random_plan("object"))
        for name in ("reconstruct","weighted"):
            z = optim[name]
            a,b = fields[name]
            self.assertEqual(z,decide(*map(np.asarray,params[name])))
            weights = np.ones(196) if name=="reconstruct" else d**2
            def loss(group):
                f = rows[group]
                return np.sum(weights[group]*np.mean((f-f.mean(0))**2,axis=1))
            actual = sum(loss(s) for s,t in pieces(z,"hot"))
            self.assertAlmostEqual(a.sum()-actual,z["score"],places=9)
        static = np.zeros((196,1))
        a = np.arange(196).astype(float)
        blank,_ = plan_one(static,a,"x")
        self.assertEqual(blank["reconstruct"]["score"],0.)
        self.assertEqual(blank["weighted"]["score"],0.)
        self.assertEqual(blank["anomaly"]["hot"],[45,46,47,48])

    def test_order_and_contents(self):
        for left,right in ((0,132),(60,60),(119,119),(28,34),(20,128)):
            pair = [product(left,right),product(right,left)]
            z = plan(pair,"test")
            other = plan(pair[::-1],"test")
            for field in ("hot","cold","coarse"):
                self.assertEqual(z[field],other[field])
            for k in ("hot","cold"):
                parts = pieces(z,k)
                features = torch.arange(196,dtype=torch.half)[:,None]
                (detail,copy),ids,a = pooling(features,parts)
                self.assertEqual(list(a).count(1),16)
                self.assertEqual(list(a).count(4),29)
                self.assertEqual(list(a).count(16),4)
                self.assertEqual(int(a.sum()),196)
                self.assertTrue((ids[1:]>ids[:-1]).all())
                for i,(s,t) in enumerate(parts):
                    self.assertEqual(float(detail[i,0]),sum(s)/len(s))
                    self.assertEqual(float(copy[i,0]),sum(t)/len(t))
                self.assertEqual(float((detail[:,0]*a).sum(dtype=torch.float32)),
                                 float((copy[:,0]*a).sum(dtype=torch.float32)))

    def test_post_query_bias(self):
        pair = [product(0,132),product(50,20)]
        z = plan(pair,"test")
        b = torch.ones((2,60),dtype=torch.long)
        b[1,-3:] = 0
        for name in ARMS:
            w = torch.tensor(weights(z,name))
            self.assertAlmostEqual(float(w.double().sum()),49,places=5)
            m = corrected(b,5,w*4,60)
            self.assertTrue(torch.equal(m[:,:,-1:],corrected(b,5,w*4,1)))
            self.assertTrue(torch.all(m[:,:,53,5:54]==0))
            self.assertTrue(torch.all(m[:,:,54:,:5]==0))
            self.assertEqual(float(m[0,0,54,55]),torch.finfo(torch.half).min)
            self.assertEqual(float(m[1,0,-1,57]),torch.finfo(torch.half).min)
            self.assertTrue(torch.allclose(m[0,0,54,5:54].float().exp(),w,rtol=.001))
            if name.endswith(".both"):
                self.assertEqual(torch.sum(w==4).item(),4)
                self.assertEqual(torch.sum(w==.25).item(),16)
                self.assertEqual(torch.sum(w==1).item(),29)
