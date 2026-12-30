"""V2. Role/region signs, denominator stability and paired inference."""
from itertools import product
import unittest

import numpy as np

from e002 import inc_response as v


class Sensitivity(unittest.TestCase):
    def test_ratio(self):
        x = np.array([[[4.,2.],[3.,1.]],[[3.,.5],[6.,2.]],[[2.,1.],[4.,2.]]])
        out = v.responses(x)
        np.testing.assert_array_equal(out["W"],[0,1,.5])
        np.testing.assert_array_equal(out["win"],[0,1,0])
        np.testing.assert_array_equal(out["T"],[1,0,0])
        np.testing.assert_allclose(out["delta"],[np.log(2./3.),np.log(2.),0])
        np.testing.assert_array_equal(out["W"],v.responses(x*np.array([3.,1.])[None,:,None])["W"])
        np.testing.assert_allclose(-out["delta"],v.responses(x[:,:,::-1])["delta"],atol=1e-14)
        np.testing.assert_allclose(-out["delta"],v.responses(x[:,::-1])["delta"],atol=1e-14)

    def test_zero_dose(self):
        with self.assertRaises(ValueError):
            v.responses(np.zeros((2,2,2)))

    def test_center(self):
        g = np.array([0,0,0,1,1,1])
        w = v.bootstrap(2,100,42)
        x = np.array([0.,1.,2.,7.,8.,9.])
        y = np.array([2.,1.,0.,9.,8.,7.])
        self.assertGreater(np.corrcoef(x,y)[0,1],0)
        self.assertAlmostEqual(v.correlation(x,y,g,w)["value"],-1)
        self.assertEqual(v.correlation(x,np.ones_like(y),g,w)["value"],"")

    def test_orientation_and_gates(self):
        ids = list(range(8))
        pairs = {i:dict(product=i//2,bin="tiny",code="QS",same_p=1) for i in ids}
        dose,rows = {},{}
        for m,s,i,r in product(v.MODELS,v.SUPPORTS,ids,v.ROLES):
            key = (m,s,i,r)
            for h,a in product(v.TAPS,v.REGIONS):
                dose[key,h,a] = 1.+(r=="visible" and m=="ad" and a=="t")
            for a in ("t","rt","p","rp"):
                value = int(a=="rt" and r=="visible")
                rows[key,a] = value,value
        out = v.analyze(ids,pairs,dose,rows,draws=50)
        for z in out["cases"]:
            self.assertEqual((z["E_D"],z["E_rank"],z["E_yes"]),(1.,1.,1.))
        a,b = out["decision"]
        self.assertTrue(a["higher_ad"])
        self.assertFalse(b["candidate"])
        for i in ids:
            dose[("ad","R2",i,"visible"),"z","p"]=3.
        a,b = v.analyze(ids,pairs,dose,rows,draws=50)["decision"]
        self.assertFalse(a["higher_ad"])


if __name__=="__main__":
    unittest.main()
