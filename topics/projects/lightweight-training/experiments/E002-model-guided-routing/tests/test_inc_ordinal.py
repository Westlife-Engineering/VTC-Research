import unittest
import numpy as np
from e002.inc_ordinal import aggregate,edge_score,flips


class TestOrdinal(unittest.TestCase):
    def test_constant_rank_order_and_ties(self):
        x = np.arange(8,dtype=float)
        for score in (np.stack([np.exp(x),2*x]),np.tile(x,(2,1))):
            win,yes,no,t = flips(score,0.)
            self.assertFalse(win.any() or yes or no)
            self.assertFalse(t["loss"].any())
        win,pos,neg,t = flips(np.zeros((2,8)),0.)
        self.assertFalse(win.any() or pos or neg)
        self.assertEqual(t["unresolved"].tolist(),[6,6])

    def test_independent_permutations_and_true_label_swap(self):
        x=np.zeros((2,12,2,2,2,8))
        x[:,:,:,:,0,:2] = [.2,-.2]
        x[:,:,:,:,1,:2] = [-.2,.2]
        x[0,6:]=x[0,6:,:,:,::-1,:]
        x[1,3:]=x[1,3:,:,:,::-1,:]
        arr,match,t=edge_score(x,.125)
        out=aggregate(arr,match,[dict(left=0,right=1)])[0]
        np.testing.assert_allclose(out[0,0],[6,6,1,0,1,0,1])
        np.testing.assert_allclose(out[1,1],[-4.5,-1.5,.125,.375,.125,.375,.125])
        self.assertFalse(edge_score(x,.21)[0][...,2].any())

    def test_mutual_without_other_competitors(self):
        x=np.array([[3,2,0,0,0,0,0,0],[2,3,0,0,0,0,0,0]])
        win,yes,no,t=flips(x,0)
        self.assertTrue(yes)
        self.assertFalse(win.any() or no)
