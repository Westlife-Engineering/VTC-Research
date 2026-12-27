"""Synthetic calibration, tie, topology and staged-call invariants for D107."""
from collections import defaultdict
import unittest
from unittest.mock import patch
import numpy as np
import spatial_review as z


class SpatialReview(unittest.TestCase):
    def test_boundary(self):
        g=np.random.default_rng(8)
        for n in (3,19,20,51,104):
            x=g.integers(0,n,(n+5,8))
            x[:,1:]=np.minimum(x[:,1:],x[:,0:1])
            y=g.integers(0,n,n+5)
            for both in (False,True):
                for fixed,q,tx,ty,alarm,calls in z.boundary(x,y,n,both):
                    for j in range(x.shape[1]):
                        h=0 if fixed else j
                        u=np.asarray([(x[:n,h]<v).sum() for v in x[:,j]])
                        v=np.asarray([(y[:n]<a).sum() for a in y])
                        if both:
                            np.testing.assert_equal(alarm[:,j],np.minimum(u,v)>q[h])
                            np.testing.assert_equal(calls[:,j],u>q[h])
                        else:
                            np.testing.assert_equal(alarm[:,j],u>q[h])
                            self.assertFalse(calls[:,j].any())

    def test_same(self):
        x=np.ones((103,3))
        for _,_,_,_,a,c in z.boundary(x,x[:,0],100,True):
            self.assertFalse(a.any() or c.any())

    def test_nondecrease_rejected(self):
        a=np.zeros((30,2))
        a[-1,1]=1
        with self.assertRaises(AssertionError):
            list(z.boundary(a,a[:,0],19,False))

    def test_direction(self):
        x=np.array([0.,2.,3.])
        prev=np.array([2.,2.,4.])
        b=x>1
        r=prev>1
        floor=x>3
        top=x==prev
        v=z.detail({},np.ones(3,bool),x,top,floor,b,r,b,prev,r)
        self.assertEqual((v["protected"],v["changeable"],v["removed"]),(1,2,1))
        self.assertEqual((v["cal_down"],v["own"]),(2,0))

    def test_endpoints(self):
        g=np.random.default_rng(42)
        n,m=62,12
        cal=[dict(dataset="d",product="p",group_id=str(j),label=0,tiny=False) for j in range(n)]
        test=[dict(dataset="d",product="p",group_id=str(n+j//2),label=int(j>=4),tiny=4<=j<8)
              for j in range(m)]
        tiny=np.array([r["tiny"] for r in test])
        y=np.array([r["label"] for r in test],bool)
        maps=g.random((n+m,576),dtype=np.float32)
        peaks=z.sp.evaluate(maps,z.sp.permutations(8))
        x={a:peaks[a] for a in z.FIRST}
        x.update({a:g.integers(0,12,n+m).astype(float) for a in (z.AP,z.am.P,z.am.M)})
        tab=defaultdict(list)
        with patch.object(z.p,"REPS",42),patch.object(z.p,"BASE",43):
            checks=z.bootstrap(test,cal,x,y,tiny,[g,g])
        args=("d","p",x["d16"],x[z.AP],peaks,n,tiny,y,~tiny,checks,tab)
        out=z.ablation(*args)
        self.assertEqual(out[True,False].shape,(11,5))
        self.assertEqual(len(tab["products"]),20)
        for m in (True,False):
            self.assertTrue(np.all(out[m,True]<=out[m,False][:1]))
        with patch.object(z,"REPS",8):
            z.random_summary("d",z.JOINT,True,out[True,True],np.array([4,8,4]),tab)
        self.assertEqual((len(tab["draws"]),len(tab["random"])),(8,9))
        checks["adjacent"][0][1]^=True
        with self.assertRaises(AssertionError):
            z.ablation(*args)
