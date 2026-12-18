import unittest
import numpy as np
import response_scale as p
import assess_elastic as ae
from common6 import ALL


class ElasticTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(322)
        self.f=rng.normal(size=(4,len(p.m.PATHS)))
        self.y=rng.normal(size=(16,len(p.FORMULA)))
        self.y[:,3]=self.y[:,2]

    def test_grid(self):
        self.assertEqual(len(p.PATHS),4301)
        self.assertEqual(len(p.ARMS),12967)
        self.assertEqual(len(p.REFERENCE),51)
        self.assertEqual(len(set(p.PRIMARY)),10)
        self.assertEqual(len(list(ae.axis_sets())),44)

    def test_step(self):
        z=np.array([1.,1.999,2.,2.001,3.])
        np.testing.assert_array_equal(p.fraction(z,2.,0.),[0,0,1,1,1])
        np.testing.assert_allclose(p.fraction(z,2.,2.),[0,.4995,.5,.5005,1])

    def test_constant(self):
        chosen,delta=p.route(self.f,np.zeros_like(self.y))
        self.assertTrue((chosen==p.HOST[0]).all() and not delta.any())

    def test_witness(self):
        ix=[p.PATHS.index(a) for a in p.REFERENCE]
        chosen,delta=p.route(self.f,self.y)
        inputs={k:self.f[:,p.m.PATHS.index(next(a for a,b in p.m.WITNESS.items()
                if b=='DET_'+k))] for k in p.past.GATES}
        near={key:np.tile(np.arange(12),(len(self.f),1)) for key in p.past.DESCRIPTION}
        q,r,_=p.past.assign(inputs,self.y,near,
                        specs={k:p.past.PROBES[k] for k in p.REFERENCE.values()})
        np.testing.assert_array_equal(chosen[:,ix],q)
        np.testing.assert_array_equal(delta[:,ix],r)

    def test_holdout(self):
        a,d=p.route(self.f,self.y)
        b,e=p.route(self.f[1:3],self.y)
        np.testing.assert_array_equal(a[1:3],b)
        np.testing.assert_array_equal(d[1:3],e)

    def test_read(self):
        x=np.random.default_rng(64).normal(size=(len(self.f),len(ALL)))
        a,d=p.route(self.f,self.y)
        out=p.gather(x,a,d)
        lo=len(ALL)
        hi=lo+len(p.PATHS)
        raw=x[np.arange(len(self.f))[:,None],a]
        np.testing.assert_array_equal(out[:,lo:hi],raw)
        np.testing.assert_allclose(out[:,hi:hi+len(p.PATHS)],x[:,[ALL.index('AP192')]]+d)
        np.testing.assert_allclose(out[:,hi+len(p.PATHS):],raw-d)

    def test_paired(self):
        arms=set(p.ARMS)
        for pairs in ae.families().values():
            self.assertEqual(len(set(pairs)),len(pairs))
            self.assertTrue(all(a in arms and b in arms and a!=b for a,b in pairs))
        for terms in ae.contrasts().values():
            for _,coef in terms:
                self.assertAlmostEqual(0.,sum(w for a,w in coef))
                self.assertTrue(all(a in arms for a,w in coef))

    def test_ranges(self):
        q=np.zeros((10,len(p.ARMS)))
        q[1:,:]+=np.arange(9)[:,None]
        rows=list(ae.radii('dummy',{'metric':q}))
        self.assertTrue(all(r['radius']==0 and r['joint_valid']==9 for r in rows))


if __name__=='__main__':
    unittest.main()
