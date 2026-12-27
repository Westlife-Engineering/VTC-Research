import unittest
import numpy as np
import torch
import torch.nn.functional as F
from dispatch import DATA,AD2,AD2_MANIFESTS,dataset_for
from reservoir.screen import shuffled,greedy
from reservoir.bank import Packed
from reservoir.witness import upper_by_index
from reservoir.adaptive import policy,wide,search,second
from reservoir.scale_delta import decompose
from smalltower.peaks import raster
from subpatch.online import neighborhoods
from mapfusion.live import peaks


class Reservoir(unittest.TestCase):
    def test_manifest(self):
        self.assertEqual(dataset_for("unknown"),DATA)
        self.assertEqual(dataset_for("other","own"),"own")
        for h in AD2_MANIFESTS:
            self.assertEqual(dataset_for(h),AD2)
            self.assertEqual(dataset_for(h,AD2),AD2)
            with self.assertRaises(ValueError):
                dataset_for(h,DATA)

    def test_shuffle(self):
        idx=shuffled((16,2,17,11),5)
        np.testing.assert_array_equal(idx,shuffled((16,2,17,11),5))
        self.assertTrue((idx!=np.arange(len(idx))).all())
        start=0
        for n in (16,2,17,11):
            np.testing.assert_array_equal(np.sort(idx[start:start+n]),np.arange(start,start+n))
            start+=n

    def test_greedy(self):
        d=np.random.default_rng(9).uniform(size=(5,64,41))
        for how in ("avg","tail"):
            keep=greedy(d,how)
            self.assertEqual(len(set(keep)),8)
            selected=[]
            for i in keep:
                def loss(j):
                    z=d[:,selected+[j]].min(1)
                    return np.mean(np.sort(z,axis=1)[:,-2:] if how=="tail" else z)
                self.assertEqual(i,min((j for j in range(64) if j not in selected),key=loss))
                selected.append(i)

    def test_witness_and_tiles(self):
        torch.manual_seed(103)
        n=8
        refs=F.normalize(torch.randn(16,n*n//4,4,384),dim=-1)
        q=F.normalize(torch.randn(n*n,384),dim=-1)
        b=Packed(refs,14*n,(1,2,4))
        d=b.whole(q)
        best=(q@b.keys.T).argmax(1)
        self.assertTrue(torch.allclose(upper_by_index(q,b.keys,best),d,atol=2.e-6))
        worst=(q@b.keys.T).argmin(1)
        self.assertTrue((upper_by_index(q,b.keys,worst)>=d-2.e-6).all())
        for t in (1,2,4):
            bound=b.bound(q,t)
            self.assertTrue((bound>=d-2.e-6).all())
            if t==4:
                torch.testing.assert_close(bound,d)
            for mode in ("g2","far32"):
                score,_,pair=b.choose(d,mode)
                pred,ids,rows,rounds,full=b.solve(q,mode,b,t,(8,24))
                torch.testing.assert_close(pred,score,atol=2.e-6,rtol=0)
                torch.testing.assert_close(ids,pair)
                self.assertEqual(rows,(8,32,96)[rounds-1])
                self.assertEqual(full,rounds==3)
        idx=raster(b.index,n)
        low=torch.randn(n*n,dtype=torch.double)
        z=(d[idx].double()-.6)/.12
        for both in (False,True):
            mix=.5*(low+z)
            allrows=torch.stack((z,mix)) if both else mix[None]
            y,_,pair=peaks(allrows,n,b.x,b.y)
            for limits in ((),(8,24)):
                val,ix,work,rounds=search(b,q,2,(None,idx),low,(.6,.12),both,limits)
                torch.testing.assert_close(val,y,atol=2.e-5,rtol=0)
                torch.testing.assert_close(ix,pair)

    def test_observable_policy(self):
        self.assertFalse(wide(0,21))
        self.assertTrue(wide(0,2))
        self.assertEqual(policy("guardWide",True,1.),"positive")
        self.assertEqual(policy("guardWide",True,np.nextafter(1.,2.)),"rayTop")
        self.assertEqual(policy("guardVH",True,0.),"need")
        self.assertEqual(policy("guardVH",False,.3),"rayTop")
        self.assertEqual(policy("farWide",True,None),"positive")
        # Corner duplicates, zero displacement -> pick highest non-self.
        ns=neighborhoods(20)[0]
        z=np.where(ns==20,3.,0.)
        self.assertEqual(second(0,7*300+7,z,True,ns),20)
        self.assertEqual(second(0,7*300+11,z,True,ns),1)
        self.assertEqual(second(0,11*300+11,z,True,ns),21)
        self.assertEqual(second(0,11*300+11,z,False,ns),20)

    def test_cohort_exchange(self):
        x=np.random.default_rng(7).uniform(size=(6,30))
        x[:2]=x[:2]>.5
        a,b,c,d,e,f=x
        s=decompose(a,b,c,d,e,f)
        r=decompose(b,a,e,f,c,d)
        for k in ("cohort","diff","base","final","common_base","common_final"):
            np.testing.assert_allclose(s[k],-r[k])
        np.testing.assert_allclose(s["diff"],a*(d-c)-b*(f-e))


if __name__=="__main__":
    unittest.main()
