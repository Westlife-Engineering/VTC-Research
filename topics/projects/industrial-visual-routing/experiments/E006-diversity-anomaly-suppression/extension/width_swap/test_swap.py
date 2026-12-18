import unittest
import numpy as np
import swap as s


class Swap(unittest.TestCase):
    def test_counts(self):
        self.assertEqual(len(s.names('SW2022')),4)
        self.assertEqual(len(set(s.HARD.values())),168)
        for arm,ref in s.HARD.items():
            a,b=[s.p.DESIGN[k] for k in (arm,ref)]
            self.assertEqual((a['low'],a['context'],0.),(b['low'],b['context'],b['high']))

    def test_simple(self):
        h,w,bh,bw=np.array([[2.,5.,0.],[3.,7.,0.],[0.,1.,-1.],[3.,4.,-1.]])
        r,b=s.crossed(h,w,bh,bw)
        np.testing.assert_array_equal(r,[0.,4.,0.])
        np.testing.assert_array_equal(b,[5.,8.,0.])

    def test_invariance(self):
        x=np.array([1.,-2.,1.,2.])
        r,b=s.crossed(x,x,x,x)
        self.assertTrue(np.array_equal(r,x) and np.array_equal(b,x))
        with self.assertRaises((RuntimeError,ValueError,AssertionError)):
            s.crossed(x,x,x,np.full(4,np.nan))

    def test_terms(self):
        v=np.array([10.,13.,9.,18.])
        self.assertEqual(v@s.TERMS['interaction'],6.)
        self.assertEqual(v@s.TERMS['residual'],6.)
        self.assertEqual(v@s.TERMS['offset'],2.)
        for g,items in s.pairs().items():
            self.assertEqual(len(set(items)),2184)
            self.assertTrue(all(a!=b for a,b in items))
        for k in s.TERMS:
            self.assertEqual(len(s.contrasts(k)),2184)

    def test_ties(self):
        values=np.array([[1.,2.],[1.,4.],[1.,1.],[0.,0.]])
        parts=s.parts([1,1,0,0],values,[1,0,1,0])
        np.testing.assert_allclose(parts['within'],[.25,.5])
        np.testing.assert_allclose(parts['low'],[1/3,.5])
        np.testing.assert_allclose(parts['across'],[1/3-.25,0.])
        np.testing.assert_allclose(parts['ap'],[2/3,1.])

    def test_empty_side(self):
        ranks=np.arange(6,dtype=float).reshape(-1,1)
        for high in (False,True):
            parts=s.parts([0,0,0,1,1,1],ranks,[high]*6)
            self.assertEqual(parts['within'][0],float(high))
            self.assertEqual(parts['across'][0],0.)
            self.assertEqual(parts['low'][0],float(not high))


if __name__=='__main__':
    unittest.main()
