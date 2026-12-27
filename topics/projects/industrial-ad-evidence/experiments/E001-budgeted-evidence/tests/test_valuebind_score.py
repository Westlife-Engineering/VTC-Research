import unittest
import numpy as np
from common import save
from scorecard import parents
from valuebind.cancel import align
from valuebind.score import across_orders,contrast,direction


class Sign(unittest.TestCase):
    def test_repair(self):
        arms={}
        for a in ("base","letter.k"):
            for s in (1,-1):
                arms[f"{a}.{s}"]=[dict(top=[i*10+s,100+i*10+s],mass=[0.,0.],scores=[[s],[-s]]) for i in range(2)]
        align(arms)
        self.assertEqual(arms["letter.k.cancel"][0]["top"],[-1,101])
        self.assertEqual(arms["base.double"][1]["top"],[11,109])
        self.assertEqual(arms["letter.k.cancel"][1]["scores"],[[-1],[-1]])

    def test_forward_and_inverse(self):
        x=np.array([[[1.,2.,3.,4.],[7.,8.,9.,10.]]])
        y=np.array([[[8.,9.,10.,7.],[4.,1.,2.,3.]]])
        np.testing.assert_equal(across_orders(x),y)
        np.testing.assert_equal(across_orders(y),x)
        d=direction("toy","value","k",x,x,y,-x)
        self.assertEqual((d["win_both"],d["scale"]),(1,1.))

    def test_matching_base(self):
        cases=[dict(scores=[[0.,2.,4.,6.,10.],[3.,5.,7.,9.,0.]]),
               dict(scores=[[0.,1.,2.,3.,0.],[6.,6.,6.,6.,0.]])]
        base=[dict(scores=[[0.,0.,0.,0.,0.],[3.,5.,7.,9.,0.]]),
              dict(scores=[[0.,0.,0.,0.,0.],[0.,0.,0.,0.,0.]])]
        np.testing.assert_equal(contrast(cases,base),[[-1.5,-.5,.5,1.5],[0.,0.,0.,0.]])


if __name__=="__main__":
    r=unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromTestCase(Sign))
    assert r.wasSuccessful() and r.testsRun==3
    save("summary.json",dict(inputs=parents(),passed=r.testsRun))
