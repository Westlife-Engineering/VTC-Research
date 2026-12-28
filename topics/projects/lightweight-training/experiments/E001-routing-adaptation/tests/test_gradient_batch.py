"""Synthetic checks only. No checkpoint, training or evaluation files."""
import unittest

import numpy as np
import torch

from lt import gradient_batch as gb


class BatchTests(unittest.TestCase):
    def test_shuffled_derivatives(self):
        x = np.array([[.2,-.3,2.,1.],[-.1,1.,4.,-2.]])
        order = np.array([[2,3,1,0],[3,0,2,1]])
        y = np.array([3,1])
        ce,shift = gb.derivatives(x,y,order)
        for i,z in enumerate(x):
            scores = torch.tensor(z[order[i]],requires_grad=True)
            null = list(order[i]).index(3)
            target = list(order[i]).index(y[i])
            loss = -scores.log_softmax(0)[target]
            correction = gb.ng.correction(scores,null,target!=null,False)
            for value,expected in ((loss,ce),(correction,shift)):
                derivative, = torch.autograd.grad(value,scores)
                np.testing.assert_allclose(derivative.numpy(),expected[i,order[i]],atol=1e-14)
        np.testing.assert_array_equal(shift[:,-1],0.)
        with self.assertRaises(ValueError):
            gb.derivatives(x,y,order*0)

    def test_permutation_changes_alignment(self):
        v = np.array([[1.,-1.,0.],[-1.,1.,0.]])
        out = gb.coordinates(v,np.array([[0,1,2],[1,0,2]]),np.eye(3))
        self.assertEqual(gb.norm(out["semantic"].sum(axis=0)),0.)
        self.assertGreater(gb.norm(out["token"].sum(axis=0)),2.)
        np.testing.assert_array_equal(out["head"],out["token"])

    def test_gram_against_full_map(self):
        rng = np.random.default_rng(5)
        v,w = rng.normal(size=(16,5)),rng.normal(size=(5,13))
        order = np.stack([rng.permutation(5) for _ in v])
        features = gb.coordinates(v,order,w)
        full = features["token"] @ w
        np.testing.assert_allclose(features["head"]@features["head"].T,full@full.T,atol=1e-12)
        n,p = features["head"].reshape(2,2,4,5)
        a,b = full.reshape(2,2,4,13)
        for key,val in gb.stats(a,b,2).items():
            self.assertAlmostEqual(val,gb.stats(n,p,2)[key])

    def test_weighted_steps_and_cross_step_cancellation(self):
        neg = np.array([[1.],[9.]])[:,None,:]
        vis = np.array([[-1.],[9.]])[:,None,:]
        stats = gb.stats(neg,vis,2)
        self.assertAlmostEqual(stats["cancel_mean"],.5)
        self.assertAlmostEqual(stats["step_cancel"],.1)
        self.assertAlmostEqual(stats["cum_cancel"],0.)
        neg = np.array([[1.,0.],[0.,1.]])[:,None,:]
        stats = gb.stats(neg,-neg[::-1],2)
        self.assertAlmostEqual(stats["cum_cancel"],1.)
        self.assertAlmostEqual(stats["step_cancel"],1-2**-.5)
        self.assertAlmostEqual(stats["shift_mean"],1.)

    def test_shift_boundaries_and_complete_coverage(self):
        n = np.arange(6.)[:,None]**2
        p = -np.arange(6.)[:,None]
        lags = gb.shifted_residuals(n,p,3)
        direct = [sum(abs(n[i,0]+p[j,0]) for i in range(6) for j in range(6)
                      if i//3==j//3 and i!=j)]
        self.assertEqual(lags.sum(),direct[0])
        self.assertEqual(lags[0],abs(n[[2,0,1,5,3,4]]+p).sum())
        with self.assertRaises(ValueError):
            gb.shifted_residuals(n,p,4)

    def test_step_composition_and_zero_denominators(self):
        states = np.array(["normal","invisible","visible","visible"]*4)
        n,p = gb.groups(np.zeros((16,3)),states)
        empty = gb.stats(n,p,2)
        self.assertIsNone(empty["step_cancel"])
        self.assertIsNone(empty["cum_cos"])
        self.assertEqual(empty["cancel_valid"],0)
        one_side = gb.stats(n,p+1,2)
        self.assertEqual(one_side["cos_valid"],0)
        self.assertEqual(one_side["step_cancel"],0.)
        states[[0,10]] = states[[10,0]]
        with self.assertRaises(ValueError):
            gb.groups(np.zeros((16,3)),states)


if __name__ == "__main__":
    unittest.main()
