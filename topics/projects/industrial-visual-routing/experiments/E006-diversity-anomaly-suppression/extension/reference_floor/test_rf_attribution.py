import unittest
import numpy as np
from rf_attribution import leaders,rules,false_alarms,decomposition


class TestReference(unittest.TestCase):
    def setUp(self):
        self.v=np.zeros((4,6,3,4))
        self.v[:,0,:,-1]=1.
        self.v[:,1]=[2,2,4,2]
        self.v[:,4,:,-1]=1.
        self.v[1:,1,1]=[3,4,1,2]
        self.v[3,1,2]=[2,1,2,2]
        self.v[3,4,2]=[1.,0.,0.,1.]

    def test_selection(self):
        d,s,b,o=leaders(self.v,3)
        self.assertEqual(d[0,1,0].tolist(),[True,True,False])
        self.assertEqual(d[3,1,0].tolist(),[False,False,True])
        self.assertEqual(s[3,1,0].tolist(),[True,False,False])
        self.assertEqual(s[3,1,1].tolist(),[False,True,False])
        (u,v,w),h=rules(self.v,False,3)
        self.assertEqual(u[3,:,-1].tolist(),[False,False])
        self.assertEqual(v[3,:,-1].tolist(),[True,False])
        self.assertTrue(np.array_equal(v,w))
        self.assertFalse(rules(self.v,True,3)[0][0][3,1,-1])

    def test_margins(self):
        p=np.zeros((2,4,3,3,4))
        p[0,:,1]=self.v[:,1]
        p[0,:,1,:,1]=0
        p[1,:,1,:,1]=self.v[:,1,:,1]
        fixed,moving=false_alarms(self.v,p,3)
        self.assertEqual(fixed[:,0,0].tolist(),[1.,1.])
        r=decomposition(p[:,:,1,1:,-1],fixed,moving)
        self.assertTrue(np.allclose(r.sum(0)[:,-1],[1.,1.]))
        self.assertTrue(np.allclose(r.sum(0)[:,4],[2.,0.]))
        self.assertTrue(np.allclose(r[:,:,:5].sum(-1),r[:,:,5]))
