"""BF16 ties can change small apparent gains on the positive development panel."""
import unittest

import numpy as np

from lt.score_compare import tie_sensitivity, NONE


class TiesTest(unittest.TestCase):
    def test_leading_null_and_tied_concrete_choices(self):
        q=dict(letters=list('ABCD'),option_ids=dict(A=NONE,B='scratch',C='dent',D='other'),target=2)
        x=[[9,1,1,0],[0,1,1,1],[7,4,1,4],[9,1,3,0]]
        t=tie_sensitivity(q,x)
        np.testing.assert_allclose(t["fractional_top1"],[.5,1/3,0,1])
        np.testing.assert_array_equal(t["strict_top1"],[0,0,0,1])
        np.testing.assert_array_equal(t["truth_margin"],[0,0,-3,2])
        np.testing.assert_array_equal(t["tied_top1"],[1,1,1,0])

    def test_invariance_to_order(self):
        x=np.array([[0,3,3,0],[3,1,0,0],[2,0,1,2]])
        opts=np.array([NONE,'b','c','d'])
        ref=None
        for order in ([0,1,2,3],[2,3,1,0],[1,0,2,3]):
            q=dict(letters=list('ABCD'),option_ids=dict(zip('ABCD',opts[order])),target=order.index(2))
            t=tie_sensitivity(q,x[:,order])
            if ref is not None:
                for key,val in t.items():
                    np.testing.assert_array_equal(ref[key],val)
            ref=t
