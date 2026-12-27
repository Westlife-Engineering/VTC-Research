import itertools
import unittest
import numpy as np
import partner_bound as b


class Bounds(unittest.TestCase):
    def test_every_legal_pair(self):
        rng=np.random.default_rng(125)
        for n in (2,3,7,16):
            for j in range(21):
                hi=rng.integers(0,20,size=n)*.25
                mad=(np.float64(rng.random()),np.float64(rng.random()+.05))
                selected=set()
                for i,k in itertools.combinations(range(n),2):
                    if b.pair_value(hi[i],hi[k],mad)>=b.T-b.GAP:
                        selected.update([i,k])
                self.assertEqual(set(b.partners(hi,mad)),selected)

    def test_sufficient(self):
        rng=np.random.default_rng(576)
        for n in (4,576):
            for j in range(60):
                hi=rng.random(n)*6-2
                low=hi-rng.random(n)*3
                truth=low+rng.random(n)*(hi-low)
                mad=(np.float64(.5),np.float64(.8))
                actual=b.certify(truth,truth,mad)
                for mode in b.MODES:
                    r,k,t=b.simulate(low,hi,truth,truth,mad,mode)
                    self.assertTrue(r=="?" or r==actual)
                    self.assertLessEqual(k+t,n)
                    if "partners" in mode:self.assertEqual(actual,r)
                    left=np.maximum(low,truth-.05);right=np.minimum(hi,truth+.05)
                    new,_,_=b.simulate(low,hi,left,right,mad,mode)
                    self.assertTrue(new=="?" or new==actual)

    def test_cut_and_equal(self):
        mad=(np.float64(0),np.float64(1))
        threshold=b.T*b.MAD_TO_SD
        x=np.full(576,threshold,dtype=float)
        self.assertEqual(len(b.partners(x,mad)),576)
        self.assertEqual(b.simulate(x-1,x,x,x,mad,"two_then_partners"),("?",2,574))
        x[:]=threshold-1e-8
        self.assertEqual(len(b.partners(x,mad)),0)
        x[:3]=threshold+1e-8
        self.assertEqual(b.partners(x,mad).tolist(),[0,1,2])
        self.assertEqual(b.simulate(x-1,x,x,x,mad,"two_then_partners"),("H",2,0))

    def test_cost(self):
        from two_cell import QUERY
        self.assertEqual(b.costs(32,8,("H",2,0))["query_bytes"],4*QUERY)
        self.assertEqual(b.RETURN,30720)
        for n in (12,32):
            for cap in b.CAPS:
                p=b.costs(n,cap,("?",0,0))
                self.assertEqual(p["full_pairs"],p["pairs"])
                self.assertEqual(p["gpu_upload"],p["host_upload"])
                v=b.costs(n,cap,("L",2,10))
                self.assertEqual(v["queries"],12)
                self.assertEqual(v["host_scan_min"],2*(n-cap)*b.MIDDLE)
                self.assertEqual(v["gpu_upload"],n*b.MIDDLE)
                self.assertEqual(v["host_upload"],cap*b.MIDDLE)

    def test_maps(self):
        rng=np.random.default_rng(414)
        pre,post=rng.random((2,3,576,4),dtype=np.float32)
        a=rng.random(576,dtype=np.float32)
        coeff=(rng.random((1,4,1)),rng.random((1,4,1))+.01)
        v=b.intervals(a,pre,post,coeff,0)
        w=b.intervals(a,pre,post,coeff,b.ERR)
        self.assertTrue(np.array_equal(v[2],v[3]))
        self.assertTrue((w[2]<=v[2]).all() and (w[3]>=v[2]).all())
