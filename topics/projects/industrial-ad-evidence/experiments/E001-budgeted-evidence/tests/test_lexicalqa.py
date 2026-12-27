import unittest
import numpy as np
from lexicalqa.parts import measure,direction
from lexicalqa.freeze import overlap


def score(values):
    return dict(logp=values,score=values,pred=[3]*len(values))


class TestLexical(unittest.TestCase):
    def test_lcp(self):
        self.assertEqual(overlap([1,2],[1,2,3]),2)
        self.assertEqual(overlap([1,2,5],[1,3,5]),1)
        self.assertEqual(overlap([1],[2]),0)

    def test_did(self):
        z=np.array([[-1.,-2.],[-3.,-1.]])
        a=direction(z)
        self.assertEqual(a["d"],1.5)
        self.assertEqual(a["both"],1)
        self.assertEqual(direction(z+np.array([[7.,0.]]))["d"],1.5)
        self.assertEqual(direction(z[::-1])["d"],-1.5)

    def test_prefix_cancellation(self):
        p=[[score([-1.,-1.,-2.,-3.]),score([-1.,-2.,-7.])],
           [score([-3.,-3.,-1.,-2.]),score([-3.,-1.,-1.])]]
        x=measure(p,[3,2],1,[True,False])
        self.assertEqual(x["opening"]["d"],0)
        self.assertEqual(x["first"]["d"],1.5)
        self.assertEqual(x["text"]["d"],1.)
        self.assertEqual(x["strip"]["d"],1.5)
        self.assertEqual(x["with_end"]["d"],3.5)
        self.assertNotAlmostEqual(x["specific"]["d"],x["per"]["d"])
        with self.assertRaises(AssertionError):
            measure(p,[3,2],2,[False,False])

    def test_single_token(self):
        p=[[score([-1,-3]),score([-2,-1])],[score([-3,-1]),score([-2,-1])]]
        x=measure(p,[1,1],0,[False,False])
        self.assertEqual(x["first"],x["text"])
        self.assertEqual(x["per"],x["specific"])
        self.assertEqual(x["tail"]["d"],0)
        self.assertEqual(x["with_end"]["d"],0)

    def test_no_future_effect(self):
        p=[[score([-1,-3,-1]),score([-2,-3,-1])],[score([-3,-3,-1]),score([-2,-3,-1])]]
        with self.assertRaises(AssertionError):
            measure(p,[2,2],1,[False,False])
