"""P30 checks independent of the native sweeps."""
import unittest
import numpy as np
import rb_data as t
import rb_compact as c

class TestBlend(unittest.TestCase):
    def test_mad(self):
        n=np.array([[1.,1.],[1.,0.],[1.,2.]])
        values,median,mad=t.normalized(np.array([[2.,3.]]),n)
        np.testing.assert_array_equal(mad,[0,1])
        np.testing.assert_array_equal(median,[1,1])
        np.testing.assert_array_equal(values,[[1e8/1.4826,2/1.4826]])

    def test_no_mutation(self):
        self.assertEqual(len(t.source.__globals__['ARMS']),550)
        self.assertEqual(len(t.block.__globals__['ARMS']),1274)
        self.assertEqual(len(t.roster()),1274)
        self.assertEqual(sum(int(r['single'])for r in t.roster()),738)

    def test_grid(self):
        self.assertEqual(len(t.SIGNALS),2838)
        idx=t.SIGNALS.index(('blend','MS0296','CP30',-2.))
        x=np.zeros((len(t.Z),2))
        c1=np.zeros((len(t.CODES),2))
        c2=c1.copy()
        c2[t.CODES.index('CP30')]=[-.25,.75]
        np.testing.assert_array_equal(t.signal((x,c1,c2),idx),[.5,-1.5])
        self.assertTrue(all(-a in t.ALPHA for a in t.ALPHA))

    def test_runs(self):
        y=np.tile(np.array([[3,9],[3,9],[2,7],[9,9]]),(2,1,1))
        y[1,-1]=y[1,-2]
        a,b=c.runs(y)
        np.testing.assert_array_equal(a,[0,2,3,4,6])
        self.assertEqual(c.fingerprint(np.zeros((0,1)))['shape'],[0,1])
        self.assertNotEqual(c.fingerprint(y),c.fingerprint(y+1))

    def test_strict(self):
        x=np.array([[3,0,.1],[2,1,.01],[1,2,.04],[0,4,-.01],[4,3,.009]],float)
        d=np.array([True,True,True,False,False])[:,None]
        f={'diagnoses':d,t.V+'_held':np.repeat(x[:,None,:],12,axis=1),
              t.M+'_held':np.repeat(x[:,None,:],15,axis=1)}
        y,out=c.flags(f,None)
        np.testing.assert_array_equal(y,[[0,0],[1,1],[1,0],[0,0],[0,0]])
        self.assertEqual(out[t.V+'_missed'][3],4095)
        self.assertEqual(out[t.M+'_missed'][3],32767)
        self.assertEqual(len(out[t.V+'_minimum']),3)
