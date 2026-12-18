"""Synthetic matched-rule tests without reading dataset states."""
import unittest
import numpy as np
import precision as a


class Precision(unittest.TestCase):
    def test_tags(self):
        self.assertEqual((a.RULES[0],a.RULES[7],a.RULES[11]),
                ('original_original_original','strict_merged_merged','inclusive_merged_merged'))
        self.assertEqual(a.BOTH,2177)
        for k in range(12):
            self.assertEqual(a.ALERT_TAG[k//4]&a.AUC_TAG[(k//2)%2]&a.AP_TAG[k%2],1<<k)

    def test_rounding(self):
        x=np.arange(-30,21,dtype=float)/8
        for q in (4.99e-7,0.,-4.99e-7):
            a.resolution(x+q,'test')
            for y in (x-4.99e-7,x,x+4.99e-7):
                for c in x+q:
                    np.testing.assert_array_equal(y>c+1.e-6,a.merge(y)>a.merge(c))
                    np.testing.assert_array_equal(y>c-1.e-6,a.merge(y)>=a.merge(c))
        with self.assertRaises(ValueError):
            a.resolution(np.array([.02]),'test')

    def test_codec(self):
        x=np.zeros((8,9,4),np.uint32)
        x[:,:3,2]=121
        x[1,6:]=12
        x[-1,-1,-1]=1234
        k,y=a.compressed_runs(x)
        np.testing.assert_array_equal(a.expand_runs(k,y,(8,9)),x)

    def test_panel(self):
        rng=np.random.default_rng(20261218)
        for d in a.DS:
            mask=rng.choice([0,4095,a.ev.FULL,4,5,2**23],(12,8,2 if d==a.K else 5)).astype(np.uint32)
            u=a.pack(mask,d)
            for i,cut in enumerate(a.ev.GROUPS.values()):
                for j in range(12):
                    exp=mask[:,:,j%2] if d==a.K else mask[:,:,j//4]&mask[:,:,3+(j//2)%2]
                    np.testing.assert_array_equal((u[i]&(1<<j))>0,(exp&cut)==cut)

    def test_vm(self):
        rng=np.random.default_rng(20261217)
        r=dict(alarm=rng.integers(0,20,size=(3,2,24)),auc=rng.random((2,24)))
        ct=rng.integers(0,20,size=(3,7,7))
        x,z=rng.random((2,3,7,3))
        m=a.levels(r,ct,x,z)
        for i in range(24):
            for l,u in enumerate([0,5,3]):
                np.testing.assert_array_equal(m[:,:,l]&(1<<i)>0,
                         (ct[:,:,u]>r['alarm'][l,0,i])&(ct[:,:,u+1]<=r['alarm'][l,1,i]))
            for v,arr in enumerate([x,z]):
                np.testing.assert_array_equal(m[:,:,v+3]&(1<<i)>0,arr[:,:,0]>=r['auc'][v,i]-1.e-14)
