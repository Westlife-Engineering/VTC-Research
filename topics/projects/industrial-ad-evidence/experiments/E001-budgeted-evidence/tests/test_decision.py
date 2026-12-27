import itertools
import unittest
import numpy as np
from decision.bounded import ARMS,binary,combine,expected_calls,need,radius
from scale.score import alerts


class Decision(unittest.TestCase):
    def test_ties(self):
        x=np.array([-1.,0.,1.,2.,3.,3.,-1.,.5,6.])
        y=np.array([-1.,8.,0.,-2.,5.,-5.,-.5,1.,1.])
        for arm in ARMS:
            z=combine(x,y,arm)
            for t in np.unique(np.r_[x,z,np.arange(-1.,3.25,.25)]):
                seen=[]
                def observe(ix):
                    seen.extend(ix.tolist())
                    return y[ix]
                dec,called=binary(x,t,arm,observe)
                self.assertEqual(seen,np.flatnonzero(called).tolist())
                np.testing.assert_array_equal(dec,z>t)
                if arm.startswith("clip"):
                    np.testing.assert_array_equal(np.where(called,.5*(x+y),x)>t,z>t)

    def test_probabilities(self):
        x=np.array([1.,0.,-.5,1.,.2,2.,3.])
        y=np.array([1.,2.,0.,-1.,2.,5.,-1.])
        ctrl=np.arange(5)
        for arm in ARMS:
            z=combine(x,y,arm)
            for leave,ix in [(True,ctrl),(False,np.arange(5,7))]:
                for m in (1,3,4):
                    p=expected_calls(x,radius(arm),z,ctrl,ix,leave,m)
                    brute=[]
                    for i in ix:
                        cuts=[max(z[list(q)]) for q in itertools.combinations(ctrl[ctrl!=i],m)]
                        brute.append(np.mean([need(x[i],t,radius(arm)) for t in cuts]))
                    np.testing.assert_allclose(p,brute,atol=1.e-12)
        np.testing.assert_array_equal(alerts(np.array([[True,True],[True,False]]),2),[1.,0.])


if __name__=="__main__":
    unittest.main()
