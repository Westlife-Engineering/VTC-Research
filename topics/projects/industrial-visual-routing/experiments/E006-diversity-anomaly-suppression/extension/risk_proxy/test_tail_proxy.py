"""Small counterexamples and invariants for ordered normal-response pairs."""
import unittest
from itertools import product
import numpy as np
from common6 import ALL
import tail_proxy as d


class TestProxy(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(4711)
        self.y=rng.integers(-5,6,(12,20)).astype(float)
        self.z=rng.integers(-2,3,(12,4)).astype(float)

    def test_boundary_ties(self):
        np.testing.assert_equal(d.mass(np.array([1,2,2,2,3,4]),.5),[0,1/3,1/3,1/3,1,1])
        for q in d.TAIL:
            np.testing.assert_allclose(d.mass(np.ones(12),q),np.ceil(12*q)/12.)

    def test_off_diagonal(self):
        x,g=d.evidence(self.y)
        np.testing.assert_array_equal(x[np.arange(12),np.arange(12)],0)
        np.testing.assert_array_equal(g,d.parent.contrasts(self.y)[1])
        a,b,c=d.objective(np.ones(12),.25,x)
        np.testing.assert_allclose(a,g)
        np.testing.assert_array_equal(b+c,0.)

    def test_direct(self):
        y=self.y[:,:3]
        z=np.arange(len(y))
        delta,_=d.evidence(y)
        m,h,l=d.objective(z,.25,delta)
        for i,j in product(range(3),repeat=2):
            v=[np.sign(y[a,i]-y[b,j])/2 for a in range(9,12) for b in range(9)]
            self.assertAlmostEqual(m[i,j],np.mean(v))
            for sense,span in [(h,range(9,12)),(l,range(9))]:
                v=[np.sign(y[a,i]-y[b,i])/2 for a in span for b in span if a>b]
                self.assertAlmostEqual(sense[i],np.mean(v))

    def test_same_ties(self):
        pairs,_=d.fit(np.ones_like(self.y),self.z)
        for (s,k,q),(a,b) in zip(d.GROUPS,pairs,strict=True):
            self.assertTupleEqual((a,b),(d.ANCHOR if k=='high_only' else 0,d.ANCHOR if k=='low_only' else 0))

    def test_old(self):
        pairs,info=d.fit(self.y,self.z,True)
        e=d.parent.endpoints(self.y)[0]
        self.assertEqual(len(info),len(d.GROUPS))
        for j,(s,k,q) in enumerate(d.GROUPS):
            if k in ('G','H'):
                np.testing.assert_equal(pairs[j],e[k])
            if k=='high_only':
                self.assertEqual(pairs[j,0],d.ANCHOR)
            if k=='low_only':
                self.assertEqual(pairs[j,1],d.ANCHOR)

    def test_joint_reordering(self):
        idx=[4,7,5,3,0,1,2,11,10,6,8,9]
        a,_=d.fit(self.y,self.z)
        b,_=d.fit(self.y[idx],self.z[idx])
        np.testing.assert_array_equal(a,b)

    def test_gate(self):
        z=np.stack([np.full(4,k) for k in (-100.,2.,100.)])
        base=np.full(3,d.HOST[3])
        sel,off=d.route(z,self.y,self.z,base)
        pairs,_=d.fit(self.y,self.z)
        for j,(s,k,q) in enumerate(d.GROUPS):
            i=d.PATHS.index(d.SEEN[s,k,q,2.])
            np.testing.assert_equal(sel[:,i],d.HOST[pairs[j,[0,1,1]]])
            self.assertAlmostEqual(off[2,i],self.y.mean(0)[pairs[j,1]]-self.y.mean(0)[d.ANCHOR])

    def test_signed_rows(self):
        raw=np.arange(2*len(ALL),dtype=float).reshape(2,-1)
        sel,off=d.route(self.z[:2],self.y,self.z,d.HOST[:2])
        r=d.gather(raw,sel,off)
        for i in [1,144,1969,len(d.PATHS)-1]:
            a=d.PATHS[i]
            for j in range(2):
                self.assertEqual(r[j,d.ARMS.index(a)],raw[j,sel[j,i]])
                self.assertAlmostEqual(r[j,d.ARMS.index('ONLY_'+a)],raw[j,d.HOST[d.ANCHOR]]+off[j,i])
                self.assertAlmostEqual(r[j,d.ARMS.index('REM_'+a)],raw[j,sel[j,i]]-off[j,i])

    def test_strata(self):
        a=d.mass(self.z[:,0],.125)
        self.assertAlmostEqual(a.sum(),2.)
        with self.assertRaises(Exception):
            d.mass(np.array([2.,0.,np.nan]),.25)
