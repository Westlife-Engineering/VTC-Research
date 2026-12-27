"""Independent CPU reconstruction of every field written by R47."""
import unittest
import numpy as np
import anchor_cross as route
import anchor_cross_verify as audit
from test_anchor_cross import fields,IMAGE


class Independent(unittest.TestCase):
    def compare(self,a,z):
        s=route.select(a,z,IMAGE,route.CHECK_S)[0].tolist()
        t=route.select(a,z,IMAGE,route.CHECK_T)[0].tolist()
        truth=audit.independent(a,z,IMAGE,s,t)
        for name in route.ALL:
            value,fields=route.select(a,z,IMAGE,name)
            self.assertEqual((value.tolist(),fields),truth[name])

    def test_extremes(self):
        for m in (0,1,2,5,23,190):
            self.compare(*fields(m))

    def test_blind_and_ties(self):
        rng=np.random.default_rng(628)
        for levels in (1,3,16,100,800):
            a=rng.integers(levels,size=576).astype(np.float32)/np.float32(levels)
            z=rng.integers(32,size=576).astype(float)
            self.compare(a,z)


if __name__=="__main__":
    unittest.main()
