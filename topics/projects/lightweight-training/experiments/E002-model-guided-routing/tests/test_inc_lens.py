import unittest

import numpy as np
import torch

from e002 import inc_lens as lens


class TestLens(unittest.TestCase):
    def test_moving_none(self):
        for offset in range(9):
            base = dict(zip(lens.LETTERS,lens.CODES[offset:]+lens.CODES[:offset]))
            actual,seven,fixed = lens.permutation(base)
            self.assertEqual(actual[1,-1],seven[1,-1])
            self.assertEqual((seven[0]==seven[1]).sum(),7)
            np.testing.assert_array_equal(fixed[0],fixed[1])
            semantic = np.arange(9)
            letters = np.array([[lens.CODES.index(base[a]) for a in lens.LETTERS]])
            letters = np.concatenate([letters,np.roll(letters,-1,axis=1)])
            for m in (0,1):
                np.testing.assert_array_equal(letters[m,actual[m]],semantic)
                self.assertEqual(sorted(letters[m,seven[m,:8]]),list(range(8)))

    def test_constant_scale(self):
        x = torch.tensor([[.6,.8],[1.,0.]])
        norm = torch.tensor([2.,3.],dtype=torch.bfloat16)
        head = torch.eye(9,2,dtype=torch.bfloat16)
        out = lens.project(x,norm,head)
        np.testing.assert_allclose(out[:,:2],np.sqrt(2)*np.array([[1.2,2.4],[2.,0.]]))
        np.testing.assert_allclose(lens.project(x,norm,head,True),out,atol=.02)
        for y in (2*x, x*float("nan")):
            with self.assertRaises(ValueError):
                lens.project(y,norm,head)

    def test_pairing_matches_original(self):
        scores = np.random.default_rng(8).normal(size=(5,2,2,8))
        truth = np.array([2,3,1,6,4])
        index = np.array([[1,0,3],[2,4,0]])
        labels = truth[index]
        z,u,v = lens.events(scores,truth,index,labels)
        for i,(a,b) in enumerate(index.T):
            for m in (0,1):
                x = scores[[a,b],:,m].transpose(1,0,2).reshape(4,8)
                orig = lens.j8.signed_pair(x,lens.CODES[truth[a]],lens.CODES[truth[b]])
                for side,key in enumerate(("","n")):
                    self.assertAlmostEqual(u[i,side,m],orig["u"+key])
                    self.assertAlmostEqual(v[i,side,m],orig["v"+key])
                    self.assertEqual(z["both"][i,side,m],orig["normal_both" if side else "both"])
            np.testing.assert_array_equal(z["both"][i,:,2],z["both"][i,:,:2].min(-1))

    def test_tie_is_not_a_win(self):
        s = np.zeros((2,2,2,8))
        s[0,0,:,0] = 1
        s[1,0,:,1] = 1
        s[1,0,1,1] = 0
        idx = np.array([[0],[1]])
        truth = np.arange(2)
        outcome,_,_ = lens.events(s,truth,idx,truth[idx])
        np.testing.assert_array_equal(outcome["both"],[[[1,0,0],[0,0,0]]])
        np.testing.assert_array_equal(outcome["rank1"][:,0,2],[1,0])
        d = lens.discrepancies(s,s+2)
        self.assertEqual(d["order_changed"].sum(),0)
        self.assertEqual(d["j8_tied"].sum(),5)
        self.assertEqual(d["max_centered_error"].max(),0)

    def test_paired_weights(self):
        inv = np.array([0,1,1])
        w = np.array([1.,.5,.5])
        draws = np.array([[1,1],[0,2],[2,0]])
        z = lens.interval(np.array([1,0,-1]),inv,w,draws)
        self.assertEqual(z["value"],.25)
        self.assertEqual((z["positive"],z["negative"]),(1,1))
        self.assertLess(z["lo"],0)
        self.assertGreater(z["hi"],0)


if __name__=="__main__":
    unittest.main()
