"""D102. Compare integer ranks, repeated calibration rows and observable exits to plain loops."""
import unittest
import numpy as np

import rank_exit as re


class Test(unittest.TestCase):
    def test_both_directions_and_ties(self):
        rng=np.random.default_rng(42)
        for n in (2,19,20,21,40,47):
            t=rng.integers(0,13,size=31)
            u=rng.integers(-1,9,size=31)
            a=rng.integers(0,11,size=n)
            w=rng.integers(0,3,size=(6,n),dtype=np.int32)
            w[0]=1
            w[:,0]=1
            for b in (a, -a, np.ones_like(a),rng.normal(size=n)):
                x=re.ranks(a,t,w)
                y=re.ranks(b,u,w)
                for both in (False,True):
                    q=re.fit(x,y,w,both)
                    view,npos,eq=re.verify_calibration(x,y,q,w,both)
                    obs=re.expose(x.test,y.test,q,both)
                    op=min if both else max
                    for j,row in enumerate(w):
                        ax=np.repeat(a,row)
                        by=np.repeat(b,row)
                        z=len(ax)
                        cal=[op(sum(ax<aa),sum(by<bb)) for aa,bb in zip(ax,by)]
                        bound=sorted(cal)[z-z//20-1]
                        self.assertEqual(bound,q[j])
                        self.assertEqual(npos[j],sum(r>bound for r in cal))
                        raw=[op(sum(ax<aa),sum(by<bb)) for aa,bb in zip(t,u)]
                        self.assertEqual(list(obs.exhaustive[j]),raw)
                        d,e=sorted(ax)[bound],sorted(by)[bound]
                        self.assertEqual(list(obs.alarm[j]),[op(aa>d,bb>e) for aa,bb in zip(t,u)])
                        if both:
                            self.assertGreater(int(((ax>=d)&(by>=e)).sum()),z//20)
                        if b is a:
                            self.assertEqual(d,sorted(ax)[z-z//20-1])
                        def load(positions):
                            np.testing.assert_array_equal(positions,np.flatnonzero(obs.call[j]))
                            return y.test[j,positions]
                        lazy=re.lazy(x.test[j],load,bound,both)
                        np.testing.assert_array_equal(lazy,obs.exposed[j])
                        self.assertEqual(int(view.cutoff[j]),int(bound))

    def test_auc_vs_pairwise(self):
        rng=np.random.default_rng(12)
        z=rng.integers(0,8,(30,14))
        weight=rng.integers(0,3,(30,14))
        y=np.tile([False,True],7)
        got=re.rank_auc(z,y,weight)
        for j,w in enumerate(weight):
            pos=np.repeat(z[j,y],w[y])[:,None]
            neg=np.repeat(z[j,~y],w[~y])
            value=((pos>neg)+.5*(pos==neg)).mean()
            self.assertAlmostEqual(value,got[j])
        self.assertTrue(np.isnan(re.rank_auc(z,np.zeros(14,bool),weight)).all())

    def test_never_query(self):
        def fail(ids):
            raise AssertionError("should skip every requested y")
        np.testing.assert_equal(re.lazy(np.array([1,2]),fail,2,True),[1,2])
        np.testing.assert_equal(re.lazy(np.array([3,4]),fail,2,False),[3,4])

    def test_leave_group_out(self):
        labels={"b":[1],"a":[0,3],"c":[2]}
        alarm=np.zeros((5,4),bool)
        alarm[2,3]=True
        alarm[3,:]=True
        self.assertEqual(re.deletion_alarms(alarm,labels,2).tolist(),[False,True,False,True])
        with self.assertRaises(AssertionError):
            re.deletion_alarms(alarm,{"a":[1,3],"b":[1],"c":[0,2]},2)

    def test_validation(self):
        with self.assertRaises(AssertionError):
            re.ranks(np.ones(3),np.ones(4),np.zeros((2,3),int))
        with self.assertRaises(AssertionError):
            re.ranks(np.ones(3),np.full(2,np.nan),np.ones((2,3),int))


if __name__=="__main__":
    unittest.main()
