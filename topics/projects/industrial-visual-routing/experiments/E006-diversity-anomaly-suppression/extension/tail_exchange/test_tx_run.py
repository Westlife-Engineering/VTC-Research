import unittest
import numpy as np
import tx_run as tx


class TestDose(unittest.TestCase):
    def test_reading(self):
        a=np.zeros((3,len(tx.TRAITS)))
        a[:,0]=1
        a[0,1]=1
        a[1,7]=-2e-12
        a[1,8]=.25
        np.testing.assert_array_equal(tx.raw(tx.M,a,np.zeros_like(a)),[0,0,1])
        np.testing.assert_array_equal(tx.raw(tx.K,a,np.zeros_like(a)),[0,1,0])

    def test_rank(self):
        a=np.array([1.,5.,5.,-.25,2.,3.,.1])
        h=np.array([False,1,1,0,1,1,1],bool)
        self.assertIsNone(tx.equal_rank(a,h,0))
        for i in range(1,len(tx.RANK)):
            keys=tx.equal_rank(a,h,i)
            self.assertEqual(keys[1],keys[2])
            self.assertTrue((np.diff(keys[np.argsort(a)])>=0).all())
        exact=tx.equal_rank(a,h,len(tx.RANK)-1)
        np.testing.assert_array_equal(exact[h],[3,3,1,2,0])
        np.testing.assert_array_equal(tx.equal_rank(a,h,1)[h],[1,1,0,0,0])

    def test_paired_splits(self):
        l=np.array([1.,-1.]);u=-l
        g=u; w=np.array([1.,1.])
        a=np.array([[1,0],[0,0],[1,1]],bool)
        t,c=tx.product_scores((l,u,g,w),(l,u,g,w),None,(5,),a,~a,0)
        np.testing.assert_array_equal(t[:2],c[:2])
        np.testing.assert_array_equal(t[2:],-c[2:])
        test,none=tx.product_scores(None,(l,u,g,w),None,(5,),None,~a,1)
        np.testing.assert_array_equal(test,t)
        self.assertIsNone(none)


if __name__=='__main__':
    unittest.main()
