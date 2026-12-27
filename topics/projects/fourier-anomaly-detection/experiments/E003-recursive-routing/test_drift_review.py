import unittest
import numpy as np

import drift_review as d


class Background(unittest.TestCase):
    def test_drift_acts_only_on_location(self):
        rng=np.random.default_rng(57)
        x=rng.normal(size=(18,576))
        offset=rng.normal(size=(18,1))
        gain=rng.uniform(.3,2.,(18,1))
        p,j,z=d.interventions(x,(1.,0.))
        s,t,_=d.interventions(x+offset,(1.,0.))
        _,v,_=d.interventions(x*gain+offset,(1.,0.))
        self.assertFalse(z)
        np.testing.assert_allclose(s-p,offset.ravel())
        np.testing.assert_allclose(t["add"]-j["add"],2*offset.ravel())
        np.testing.assert_allclose(j["sub"],t["sub"])
        np.testing.assert_allclose(j["relative"],v["relative"])
        np.testing.assert_array_equal(j["adapt"],j["sub"])
        np.testing.assert_array_equal(j["null"],p)

    def test_peak_vs_central_change(self):
        x=np.ones((5,576),float)
        x[2,5]=2
        x[3,:2]=2
        x[4,11:]=2
        p,j,z=d.interventions(x,(1.,0.))
        np.testing.assert_array_equal(p,[1,1,1.5,2,2])
        np.testing.assert_array_equal(j["sub"],[0,0,.5,1,0])
        self.assertEqual(z,5)
        np.testing.assert_array_equal(j["relative"],j["sub"])

    def test_shift_slope(self):
        x=np.tile(np.arange(576,dtype=float),(16,1))
        x+=np.arange(16)[:,None]
        weights=d.fit(x,np.arange(16)[::-1])
        np.testing.assert_allclose(weights,[1,-1])
        u,v,_=d.interventions(x,weights)
        s=d.stability(u,v)
        self.assertAlmostEqual(s["sub_ratio"],0.)
        self.assertAlmostEqual(s["null_ratio"],4.)
        self.assertAlmostEqual(s["corr"],1.)
        self.assertEqual(0.,d.slope(np.ones(8),np.arange(8)))
        with self.assertRaises(AssertionError):
            d.fit(x,np.zeros(16,dtype=int))

    def test_layer_order(self):
        rng=np.random.default_rng(590)
        normal=rng.random((32,4,576))
        q=rng.random((6,4,576)).astype(np.float32)
        par=d.old.location_scale(normal,(0,2))
        result=d.combine(q,par)
        np.testing.assert_array_equal(result["d8"],q[:,1])
        np.testing.assert_array_equal(result["d16"],q[:,2])
        std=(q.astype(float)-par[0])/par[1]
        np.testing.assert_array_equal(result["d8d16"],(std[:,1]+std[:,2])/2.)


if __name__=="__main__":
    unittest.main()
