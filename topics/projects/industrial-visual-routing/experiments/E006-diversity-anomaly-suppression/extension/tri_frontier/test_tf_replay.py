"""Bitwise equality of the complete paired history is necessary for column reuse."""
import unittest
import numpy as np

from tf_replay import coalesce


class Test(unittest.TestCase):
    def test_merged(self):
        cal=np.zeros((29,8))
        test=np.zeros((29,12))
        cal[25,3]=1
        test[26,2]=1
        cal[27,3]=1
        owners,assigned,proof=coalesce(cal,test)
        np.testing.assert_array_equal(owners,np.arange(27))
        np.testing.assert_array_equal(assigned,[24,25,26,25,24])
        self.assertEqual(len(proof),27)
        self.assertEqual(len(set(proof)),3)

    def test_signed_zero(self):
        x=np.zeros((27,5))
        x[25,3]=-0.
        self.assertEqual(coalesce(x,x)[1].tolist(),[24,25,24])


if __name__=='__main__':
    unittest.main()
