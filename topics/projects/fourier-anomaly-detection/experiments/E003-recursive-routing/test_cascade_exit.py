"""Synthetic independent oracles for strict multistage calibration and visible order."""
import unittest
import numpy as np

import cascade_exit as ce


def explicit(xs, y, w, survivor):
    sample = [i for i,n in enumerate(w) for _ in range(int(n))]
    t = sorted(y[i] for i in sample)[len(sample)-len(sample)//20-1]
    bounds = []
    live = sample.copy()
    for x in xs:
        use = live if survivor else sample
        lo = min(x[i] for i in use if y[i]>=t)
        hi = max(x[i] for i in use if y[i]<=t)
        bounds.append((lo,hi))
        live = [i for i in live if lo<=x[i]<=hi]
    return t,bounds


def scalar(x,y,t,bounds):
    k = len(bounds)
    for j,(value,(lo,hi)) in enumerate(zip(x,bounds,strict=True)):
        if value<lo:
            return False,(j,value)
        if value>hi:
            return True,(2*k-j,value)
    return y>t,(k,y)


class Cascade(unittest.TestCase):
    def test_boundary_narrows_and_tie_survives(self):
        # At a 20-row cut there is one alarm (19) and one cut row (18).
        # The first stage removes the only blocker for each second-stage tail.
        y = np.arange(20,dtype=float)
        xs = np.array([[0]*18+[1,2],[9]*18+[4,-2],[5]*20],dtype=float)
        w = np.ones((1,20),int)
        full = ce.fit(xs,y,w,survivor=False)
        live = ce.fit(xs,y,w,survivor=True)
        self.assertEqual((full.lower[1,0],full.upper[1,0]),(-2,9))
        self.assertEqual((live.lower[1,0],live.upper[1,0]),(4,4))
        q = np.array([[1,1,1],[3,5,4],[5,5,5]],float)
        late = np.array([19,3,18],float)
        for rule,levels,pred in ((live,[1,5,3],[0,1,0]),(full,[3,3,3],[1,0,0])):
            f,s = ce.apply(rule,q,late)
            np.testing.assert_array_equal(s[0],levels)
            np.testing.assert_array_equal(f[0],pred)
            keep,steps = ce.apply(rule,xs,y)
            self.assertEqual(steps[0,18],3)
            np.testing.assert_array_equal(keep[0],y>18)

    def test_poison_after_exit_and_invalid_inputs(self):
        def blocked():
            self.fail("late score read after exit")
        r = ce.Rule(np.array([2.]),np.zeros((3,1)),np.ones((3,1)))
        self.assertEqual(ce.decide(r,[lambda:1,lambda:2,blocked],blocked),(True,(5,2.)))
        self.assertEqual(ce.decide(r,[lambda:-1,blocked,blocked],blocked),(False,(0,-1.)))
        self.assertEqual(ce.decide(r,[lambda:0]*3,lambda:2),(False,(3,2.)))
        xs = ([-1,2],None,None)
        f,s = ce.apply(r,xs,None)
        np.testing.assert_array_equal(f,[[False,True]])
        self.assertEqual(ce.auc(xs,None,s,np.array([False,True]),[[1,1]])[0],1)
        z = np.array([[-1,1,1],[np.nan,2,1],[np.nan,np.nan,1]])
        y = np.array([np.nan,np.inf,3])
        flag,s = ce.apply(r,z,y)
        np.testing.assert_array_equal(flag,[[0,1,1]])
        np.testing.assert_array_equal(s,[[0,5,3]])
        self.assertEqual(ce.auc(z,y,s,np.array([False,True,True]),np.ones((1,3),int))[0],1)
        with self.assertRaises(ValueError):
            ce.apply(r,z,[3,4,np.nan])
        with self.assertRaises(ValueError):
            ce.apply(r,z[:2],y)
        with self.assertRaises(ValueError):
            ce.fit(z,y,[[1,1,1]],survivor=True)
        for weights in ([[0,0]],[[1,-1]],[[1,1.5]],[[1]]):
            with self.assertRaises(ValueError):
                ce.fit([[2,3]],[1,2],weights,survivor=False)

    def test_weighted_against_expansion_and_pair_order(self):
        gen = np.random.default_rng(817)
        for k in (1,2,3):
            for n in (3,19,20,41,88):
                x = gen.integers(-3,5,size=(k,n))
                y = gen.integers(-4,10,size=n)
                w = gen.integers(0,4,size=(11,n))
                w[:,0] = 1
                q = gen.integers(-5,7,size=(k,13))
                late = gen.integers(-6,13,size=13)
                labels = gen.random(13)<.5
                v = gen.integers(0,4,size=(len(w),len(labels)))
                v[:,0] = 1
                for cond in (False,True):
                    r = ce.fit(x,y,w,survivor=cond)
                    f,s = ce.apply(r,q,late)
                    auc = ce.auc(q,late,s,labels,v)
                    cal,stage = ce.apply(r,x,y)
                    for j,wt in enumerate(w):
                        t,b = explicit(x,y,wt,cond)
                        self.assertEqual(r.cut[j],t)
                        np.testing.assert_array_equal(np.column_stack((r.lower[:,j],r.upper[:,j])),b)
                        np.testing.assert_array_equal(cal[j,wt>0],y[wt>0]>t)
                        self.assertTrue((stage[j,(wt>0)&(y==t)]==k).all())
                        keys = []
                        for i in range(len(labels)):
                            alarm,key = scalar(q[:,i],late[i],t,b)
                            self.assertEqual((f[j,i],s[j,i]),(alarm,key[0]))
                            keys.extend([(labels[i],key)]*int(v[j,i]))
                        wins = [int(a>b)+.5*int(a==b) for plus,a in keys if plus
                                for other,b in keys if not other]
                        if wins:
                            self.assertEqual(auc[j],sum(wins)/len(wins))
                        else:
                            self.assertTrue(np.isnan(auc[j]))


if __name__ == "__main__":
    unittest.main()
