import unittest
import numpy as np
from direction_signal import votes


class Direction(unittest.TestCase):
    def test_raster_order_ties(self):
        decision=votes(np.ones(256),16,list(range(16)))
        self.assertEqual(decision,dict(count=(0,True),maximum=(0,True),excess=(0,True)))

    def test_score_information(self):
        s=np.zeros(256)
        a=[0,1,2,3,4,5,6,7,16,17,128,129,130,131,132,255]
        s[a]=1.
        s[128:133]=6.
        s[255]=8.
        self.assertEqual(votes(s,16,a),dict(count=(0,False),maximum=(3,False),excess=(2,False)))
        with self.assertRaises((ValueError,AssertionError,RuntimeError)):
            votes(s,16,a[::-1])
        s[0]=np.nan
        with self.assertRaises((ValueError,AssertionError,RuntimeError)):
            votes(s,16,a)
