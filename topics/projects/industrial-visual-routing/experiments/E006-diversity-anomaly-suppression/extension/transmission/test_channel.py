import unittest
from itertools import product
import numpy as np
import channel as p
import assess_channel as assess


class Channel(unittest.TestCase):
    def setUp(self):
        self.y=np.random.default_rng(91).integers(-3,4,(14,20)).astype(float)

    def test_signs(self):
        y=self.y[:5,:4]
        counts,G,se,S=p.contrasts(y)
        for i,j in product(range(4),repeat=2):
            v=[np.sign(a[i]-b[j]) for r,a in enumerate(y) for s,b in enumerate(y) if r!=s]
            self.assertAlmostEqual(G[i,j],.5*np.mean(v))
            self.assertEqual(counts[i,j],sum(v))
            self.assertAlmostEqual(S[i,j],.5*np.sign(y[:,i]-y[:,j]).mean())

    def test_deleted(self):
        y=self.y
        g,s=p.contrasts(y)[1:3]
        results=np.array([p.contrasts(np.delete(y,i,axis=0))[1] for i in range(len(y))])
        np.testing.assert_allclose(results.mean(0),g,atol=1.e-14)
        np.testing.assert_allclose(results.std(0)*np.sqrt(len(y)-1),s,atol=1.e-14)

    def test_order(self):
        y=np.tile(np.arange(20),(12,1)).astype(float)
        policy,_,_,g,_,_=p.endpoints(y)
        for k in ('H','U'):
            self.assertEqual(policy[k].tolist(),[0,19])
        for k in ('G','J','S'):
            self.assertEqual(policy[k].tolist(),[0,1])
        for k in ('U4','Min4'):
            self.assertEqual(policy[k].tolist(),[0,1,2,3])
        self.assertAlmostEqual(g[19,0],.5)

    def test_degenerate(self):
        self.assertTrue(all(not a.any() for a in p.endpoints(np.ones_like(self.y))[0].values()))

    def test_all_tuples(self):
        g=p.contrasts(self.y[:,:4])[0]
        options=list(product(range(4),repeat=4))
        a,b=p.four(g,np.array(options).T)
        def terms(t):
            v=[(g[t[j],t[i]],j-i) for j in range(4) for i in range(j)]
            return min(r for r,w in v),sum(r*w for r,w in v)
        self.assertEqual(tuple(a),max(options,key=lambda t:terms(t)[1]))
        self.assertEqual(tuple(b),max(options,key=terms))

    def test_boundary(self):
        z=np.array([-1.,-.75,0.,.75,1.])
        self.assertEqual(p.levels_for(z,4,np.array([0.]))[:,0].tolist(),[0,1,2,3,3])

    def test_historical(self):
        rng=np.random.default_rng(43)
        z=rng.normal(size=(10,len(p.m.PATHS)))
        z[:2]=np.array([0.,2.])[:,None]
        x,s=p.prior.route(z,self.y)
        ids,shift=p.route(z,self.y,x[:,p.prior.PATHS.index(p.prior.P3)])
        for a,b in p.CHECKS.items():
            np.testing.assert_array_equal(ids[:,p.PATHS.index(a)],x[:,p.prior.PATHS.index(b)])
            np.testing.assert_allclose(shift[:,p.PATHS.index(a)],s[:,p.prior.PATHS.index(b)],atol=1.e-14)
        old=rng.normal(size=(10,len(p.ALL)))
        result=p.gather(old,ids,shift)
        np.testing.assert_array_equal(result[:,len(p.ALL):len(p.ALL)+len(p.PATHS)],
                                      np.take_along_axis(old,ids,axis=1))

    def test_comparisons(self):
        f=assess.families()
        self.assertEqual(len(f['matched']),1584)
        self.assertEqual(len(f['robust']),792)
        self.assertEqual(len(assess.contrasts()['average']),48)
        for rows in f.values():
            for a,b in rows:
                self.assertNotEqual(a,b)

    def test_decomposition(self):
        g=np.array([[0.,-.4],[.4,0.]])
        t=np.array([0.,.7,.8,1.])
        f=np.array([1.,.1,.8,0.])
        np.testing.assert_allclose(assess.predicted(np.c_[1-t,t],np.c_[1-f,f],g),.5+.4*(t-f))


if __name__=='__main__':
    unittest.main()
