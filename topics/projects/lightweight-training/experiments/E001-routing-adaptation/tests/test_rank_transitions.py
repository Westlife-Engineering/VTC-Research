import unittest
import numpy as np

from lt import rank_transitions as rt


class RankTransitions(unittest.TestCase):
    def test_full_vocab(self):
        z = np.array([[[1,0],[1,1]],[[-1,-2],[0,-1]]])
        y = np.array([[["Yes","Yes"],["Yes","invalid"]],[["No","No"],["Yes","No"]]])
        actual,strict,m,b,tie,invalid = rt.features(z,y,np.array([True,False]))
        np.testing.assert_array_equal(actual,[[1,0],[1,0]])
        np.testing.assert_array_equal(strict,[[0,1],[1,0]])
        self.assertEqual((tie.sum(),invalid.sum()),(2,1))
        np.testing.assert_array_equal(m+b,z[:,:,0])
        np.testing.assert_array_equal(m-b,z[:,:,1])

    def test_order_change(self):
        self.assertFalse(rt.unique(1,2,True))
        self.assertTrue(rt.unique(1,-.5,True))
        self.assertFalse(rt.unique(-1,1,False))
        d,h = rt.decompose(np.array([[0,0,1,1],[0,0,0,1],[1,0,1,0]]))
        np.testing.assert_allclose(d,[0,.5,-1])
        np.testing.assert_allclose(h,[1,.5,0])

    def test_conflicting_shifts(self):
        z = np.array([[-2,-1],[-4,-3],[1,2],[-3,-2],[3,4],[1,2]])
        # Feasible intervals (2,3), (-1,2), (-3,-2). Touching does not count.
        pp = np.arange(6).reshape(3,2)
        upper = rt.oracle(z,pp,np.array([False,True,False]),np.ones(3,bool))
        self.assertEqual(upper["max_four"],1)
        self.assertEqual(upper["gains_possible"],2)
        self.assertEqual(upper["gains_together"],1)
        self.assertEqual(upper["max_gain_preserving_old"],0)

    def test_unreachable(self):
        # The positive has a higher mean; no common shift can fix the disagreement.
        z = np.array([[-1,5],[-3,0]])
        upper = rt.oracle(z,np.array([[0,1]]),np.array([False]),np.array([True]))
        self.assertEqual(upper["gains_possible"],0)

    def test_repeated_pair_within_product(self):
        draws = np.array([[1,1,1],[2,2,0],[0,0,2]])
        x = np.array([True,True,False])
        r = rt.ci(dict(x=x,refit=np.tile(x,(3,1))),draws,np.ones(3,bool))
        self.assertEqual(r["x"],r["refit"])
        self.assertAlmostEqual(r["x"]["value"],2/3)
        self.assertAlmostEqual(r["x"]["lo"],.025)
