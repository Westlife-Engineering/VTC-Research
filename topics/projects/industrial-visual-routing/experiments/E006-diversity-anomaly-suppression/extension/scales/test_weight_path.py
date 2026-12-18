"""Exhaust small prefixes and stress rounding, signs, tight gaps and stable order."""
import itertools
import unittest
import numpy as np
import weight_path as w


def native(d,a,k,v):
    eligible=list(range(len(a)))
    chosen=[]
    for j in range(k):
        best=w.initial(d) if j==0 else d[chosen].min(0)
        scores=best+w.F(v)*a
        pick=eligible[int(scores[eligible].argmax())]
        chosen.append(pick)
        eligible.remove(pick)
    return np.asarray(chosen)


class Weight(unittest.TestCase):
    def test_endpoints(self):
        for v in (0.,1.,2**-30,133.56,w.CEILING):
            self.assertEqual(w.value(w.bits(v)),float(w.F(v)))
        self.assertEqual(w.search(lambda v:v>=32,True),32.)
        self.assertEqual(w.search(lambda v:v<=32,False),32.)
        self.assertIsNone(w.search(lambda v:False,True))

    def test_envelopes(self):
        rng=np.random.default_rng(913)
        for x in (0.,1.e-35,.05,1.,4096.,1.e17,w.CEILING):
            v=float(w.F(x))
            a=rng.uniform(0.,2.,500).astype(w.F)
            d=rng.uniform(-4.,4.,500).astype(w.F)
            y=d+w.F(v)*a
            self.assertTrue(np.all(w.lower(v,a.astype(float),d.astype(float))<y))
            self.assertTrue(np.all(w.upper(v,a.astype(float),d.astype(float))>y))

    def test_ties(self):
        d=np.full((6,6),.5,dtype=w.F)
        a=np.full(6,.25,dtype=w.F)
        order=np.arange(4)
        s=w.support(d,a,order)
        self.assertIsNone(w.high_set(s))
        self.assertIsNone(w.high_order(d,a,order))
        self.assertFalse(w.fp_set(123.,s))
        self.assertTrue(np.array_equal(native(d,a,4,w.bottom(d,a,order)),order))

    def test_first_change(self):
        d=np.array([[0,.25,.125,.25],[.5,0,.25,.125],[.5,.25,0,.5],[.25,.125,.25,0]],dtype=w.F)
        a=np.array([0.,1.,.625,.125],dtype=w.F)
        v=native(d,a,3,0.)
        level=w.bottom(d,a,v)
        self.assertTrue(np.array_equal(native(d,a,3,level),v))
        for x in np.linspace(0.,level,25):
            self.assertTrue(np.array_equal(native(d,a,3,x),v))
        aw,dw,ar,dr,strict=w.rivals(d,a,v)
        above=np.nextafter(w.F(level),w.F(np.inf))
        r=dr+above*ar
        self.assertTrue(np.any((r>dw)|((r==dw)&strict)))

    def test_exhaust(self):
        rng=np.random.default_rng(1601)
        successes=0
        for k in (2,3,4,5):
            for x in range(8):
                n=7
                d=rng.uniform(-.01,2.,(n,n)).astype(w.F)
                a=rng.uniform(.1,1.,n).astype(w.F)
                inside=np.argsort(-a,kind='stable')[:k]
                outer=np.setdiff1d(np.arange(n),inside)
                s=w.support(d,a,inside)
                for weight in (.125,.5,1.,4.,16.,128.,65536.):
                    if not w.fp_set(weight,s):
                        continue
                    successes+=1
                    for m in range(k):
                        for active in itertools.combinations(inside,m):
                            left=np.setdiff1d(inside,list(active))
                            div=d[list(active)].min(0) if m else w.initial(d)
                            score=div+w.F(weight)*a
                            self.assertGreater(score[left].max(),score[outer].max())
        self.assertGreater(successes,30)

    def test_extremes(self):
        rng=np.random.default_rng(1003)
        for n,k in ((10,4),(12,8),(16,9)):
            for u in range(6):
                d=rng.uniform(-.1,1.,(n,n)).astype(w.F)
                a=rng.uniform(0.,2.,n).astype(w.F)
                target=np.argsort(-a,kind='stable')[:k]
                s=w.high_set(w.support(d,a,target))
                full=w.high_order(d,a,target)
                for value in (s,full):
                    self.assertIsNotNone(value)
                for x in (s,s+2.,s*10,w.CEILING):
                    self.assertEqual(set(native(d,a,k,x)),set(target))
                for x in (full,full+1.,full*7,w.CEILING):
                    self.assertTrue(np.array_equal(native(d,a,k,x),target))
                low=native(d,a,k,0.)
                end=w.bottom(d,a,low)
                for x in (0.,end/2.,end):
                    self.assertTrue(np.array_equal(native(d,a,k,x),low))

    def test_cpp(self):
        rng=np.random.default_rng(3)
        x=rng.normal(size=(36,12))
        x/=np.linalg.norm(x,axis=1)[:,None]
        gram=(x@x.T).astype(w.F)
        d=w.F(1.)-gram
        a=rng.uniform(size=len(d)).astype(w.F)
        target=np.argsort(-a,kind='stable')[:12]
        v=native(d,a,12,0.)
        for z in (0.,w.bottom(d,a,v),3.,w.high_set(w.support(d,a,target)),w.CEILING):
            out=w.routes._trajectory(gram,d,a,k=12,lam=z)[0]
            np.testing.assert_array_equal(out,native(d,a,12,z))

    def test_bad(self):
        d=np.zeros((9,9),dtype=w.F)
        a=np.arange(9,dtype=w.F)/8
        with self.assertRaises(Exception):
            w.support(d,a,[1,2,3])
        with self.assertRaises(Exception):
            w.support(d,a,[8,8,7])
        with self.assertRaises(Exception):
            w.support(d-5.,a,[8,7,6])


if __name__=='__main__':
    unittest.main()
