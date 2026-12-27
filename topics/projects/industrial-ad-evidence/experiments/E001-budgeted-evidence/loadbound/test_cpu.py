import unittest
import numpy as np
from loadbound.design import LEVELS, bound, choose, counts, evaluate, needed, values, units


class TestDesign(unittest.TestCase):
    def test_edges(self):
        x = np.array([-1.,0.,1.,2.])
        np.testing.assert_array_equal(needed(x,0.,1.,1.),[0,1,1,0])
        np.testing.assert_array_equal(needed(x,0.,0.,0.),[0,0,0,0])
        np.testing.assert_array_equal(needed(x,0.,1.5,0.),[0,0,1,0])
        for y in range(-5,6):
            for d in [0.,1.5]:
                for u in [0.,1.]:
                    flag = np.where(needed(x,0.,d,u),(x+y)/2,x)>0
                    np.testing.assert_array_equal(flag,bound(x,y,d,u)>0)

    def test_scalar(self):
        for c in [2,3]:
            raw = np.random.default_rng(42).normal(size=(4,c,32))
            train = raw[:,:,:16]
            a,b = counts(train)
            for n,base in enumerate(train):
                for h in range(16):
                    other = np.delete(base,h,axis=1)
                    m,s = units(other)
                    x,y = values(other,m,s)
                    held = (base[0,h]-m[0,0])/s[0,0]
                    for j,u in enumerate(LEVELS):
                        for k,d in enumerate([u,1.5]):
                            t = max(min(p+u,max(p-d,(p+q)/2)) for p,q in zip(x,y))
                            b[k,j,n] -= int(held-d<=t<held+u)
            self.assertFalse(b.any())
            a,b = counts(train)
            for style in ("sym","veto"):
                d,u,_,_,_ = choose(a,b,style,5)
                evaluate(raw,train,train,d[:,None],u[:,None])
                for q,r in enumerate(u):
                    valid = np.maximum(a[int(style=="veto"),:,q],b[int(style=="veto"),:,q])<=5
                    self.assertEqual(r,max(LEVELS[valid],default=0.))

    def test_fallback(self):
        bad = np.full((2,len(LEVELS),3),16)
        d,u,*_,fail = choose(bad,bad,"veto",5)
        self.assertTrue(fail.all())
        self.assertFalse((d+u).any())
