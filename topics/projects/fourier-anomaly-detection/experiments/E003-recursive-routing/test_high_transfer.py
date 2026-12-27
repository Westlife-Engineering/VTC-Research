"""R26 transfer, exact ties and alignment controls, CPU synthetic only."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import high_transfer as m
from high_verify import rebuild
from test_joint import oracle
from frontend import P61,fit


class High(unittest.TestCase):
    def test_ties_identity_and_shift(self):
        rng=np.random.default_rng(404)
        for k in (1,2,11,576):
            a=rng.integers(k,size=576).astype(np.float32)/k
            z=rng.integers(-k,k,size=576).astype(np.float64)
            for mode in ("identity","z","shift"):
                x,t=m.transfer(a,z,mode)
                rank,ref,actual=rebuild(a,z,mode)
                self.assertEqual(x.dtype,np.float32)
                np.testing.assert_array_equal(x,ref)
                np.testing.assert_array_equal(t,rank)
                np.testing.assert_array_equal(np.sort(x),np.sort(a))
                np.testing.assert_array_equal(actual,m.descending(x))
                if mode=="identity":np.testing.assert_array_equal(x,a)
                if mode=="shift":
                    expected=np.asarray(sorted(range(576),key=lambda j:(-z[(j+288)%576],j)))
                    np.testing.assert_array_equal(t,expected)
        # Assignment order need not be the final order if the A histogram has ties.
        a=np.zeros(576,dtype=np.float32)
        z=np.arange(576,dtype=np.float64)
        x,t=m.transfer(a,z,"z")
        self.assertEqual(t[0],575)
        self.assertEqual(m.descending(x)[0],0)

    def test_reject_bad_fields(self):
        a=np.ones(576,dtype=np.float32)
        for z in (np.ones(575),np.full(576,np.nan)):
            with self.assertRaises(ValueError):m.transfer(a,z,"z")
        with self.assertRaises(ValueError):m.transfer(a.astype(np.float64),a,"z")
        with self.assertRaises(ValueError):m.transfer(a,a,"other")

    def synthetic(self,high):
        rng=np.random.default_rng(2026)
        refs=rng.random((12,4,576),dtype=np.float32)
        bank=SimpleNamespace(normal=refs,stats={P61:fit(refs)})
        maps=rng.random((4,576),dtype=np.float32)*.2
        if high:
            maps[0,5]=1.2;maps[:,[107,211]]+=.99
        z=rng.normal(size=(576,47)).astype(np.float32)
        z/=np.linalg.norm(z,axis=1,keepdims=True)
        return SimpleNamespace(bank=bank,gram=z@z.T,maps=maps)

    def test_high(self):
        f=self.synthetic(True)
        for arm,(mode,rule) in m.SPECS.items():
            order,meta=m.pick(f,arm)
            self.assertEqual(meta["branch"],"H")
            self.assertEqual(meta["action"],arm)
            self.assertEqual(meta["steps"],192 if rule=="j" else 0)
            x=m.transfer(f.maps[0],f._transfer26[-1],mode)[0]
            ref=m.descending(x)[:192] if rule=="a" else oracle(x,f.gram,192,"joint")[0]
            np.testing.assert_array_equal(order,ref)
            self.assertEqual(order[0],meta["actual_peaks"][0])
        self.assertNotEqual(meta["a_peaks"][0],meta["z_peaks"][0])

    def test_low(self):
        f=self.synthetic(False)
        base=np.arange(192,dtype=np.int64)
        with patch.object(m,"greedy",return_value=(base,dict(steps=192,action="X_RO_2_FO"))) as g:
            for a in m.SPECS:
                order,r=m.pick(f,a)
                np.testing.assert_array_equal(order,base)
                self.assertEqual(r["branch"],"L")
                self.assertNotIn("assigned_sha",r)
            self.assertEqual(g.call_count,1)
