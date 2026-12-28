"""Synthetic CPU checks for A10b. No model or data files."""
import unittest

import numpy as np
import torch

from lt import gradient_readout as gr


class Readout(unittest.TestCase):
    def test_three_objectives(self):
        # A linear head isolates the last hidden state from every upstream Jacobian.
        rng = np.random.default_rng(10)
        for n in (5,9):
            w = rng.normal(size=(n,12))
            hidden = torch.tensor(rng.normal(size=(n,12)),requires_grad=True)
            scores = hidden @ torch.tensor(w.T)
            gradients = gr.gradients(scores.detach().numpy(),np.arange(n))
            for i,g in enumerate(gradients):
                self.assertTrue(np.allclose(g.sum(axis=1),0))
                loss = torch.nn.functional.cross_entropy(scores,torch.arange(n),reduction="sum")
                if i:
                    loss = loss + sum(gr.ng.correction(s,j,False,i==2) for j,s in enumerate(scores))
                dx,dh = torch.autograd.grad(loss,(scores,hidden),retain_graph=True)
                np.testing.assert_allclose(dx.numpy(),g,atol=1e-12)
                np.testing.assert_allclose(dh.numpy(),g@w,atol=1e-12)

    def test_matching_and_counterexample(self):
        x = np.array([[0.,4.,0.]])
        a,b,c = gr.gradients(x,np.array([0]))
        self.assertTrue(np.allclose(gr.replay(a,c,np.eye(3))[:,[0,2]],1))
        w = np.diag([1.,5.,1.])
        matched = gr.replay(a,c,w)
        np.testing.assert_allclose(matched[:,[1,3]],gr.replay(a,b,w)[:,[1,3]])
        self.assertAlmostEqual(matched[0,0],1.)
        self.assertLess(matched[0,2],.8)
        self.assertGreater(abs(matched[0,1]-matched[0,3]),.01)
        self.assertEqual(gr.stats(matched)["hidden_gt10"],1)
        # A shared offset of every readout row cancels for zero-sum gradients.
        np.testing.assert_allclose(gr.replay(a,c,w+4),matched)

    def test_rotation_and_bounds(self):
        rng = np.random.default_rng(2)
        for n in (5,9):
            w = rng.normal(size=(n,16))
            x = rng.normal(size=(50,n))
            null = np.arange(len(x))%n
            a,_,c = gr.gradients(x,null)
            obs = gr.replay(a,c,w)
            bounds = gr.spectrum(w)
            self.assertTrue(np.all((1/bounds["condition"] <= obs[:,2]) & (obs[:,2]<=bounds["condition"])))
            letters = list(gr.letters("arch","toy",null,a,c,obs,w,bounds))
            self.assertEqual(sum(r["n"] for r in letters if r["layout"]=="observed"),len(x))
            self.assertEqual(sum(r["n"] for r in letters if r["layout"]=="cyclic"),len(x)*n)
            for j in range(n):
                rotated = gr.rotate(a,null,j)
                np.testing.assert_allclose(rotated[:,j],a[np.arange(len(x)),null])
                np.testing.assert_allclose(np.sort(rotated),np.sort(a))

    def test_zero_and_precision(self):
        logits = np.array([[1000.,0.,0.],[-20.,1.,3.],[0.,1.,3.]])
        a,_,c = gr.gradients(logits,np.zeros(len(logits),dtype=int))
        w = np.eye(3)
        ideal = gr.replay(a,c,w)
        rounded = gr.rounded(a,c,w)
        self.assertEqual(gr.stats(ideal)["valid"],2)
        self.assertEqual(gr.stats(rounded)["excluded"],1)
        self.assertEqual(gr.sensitivity(ideal,rounded)["paired"],2)
        self.assertGreater(gr.sensitivity(ideal,rounded)["ratio_abs_max"],0)
        self.assertIsNone(gr.stats(ideal[:1])["hidden_ratio"])
        self.assertIsNone(gr.sensitivity(ideal[:1],rounded[:1])["cos_abs_mean"])
        self.assertTrue(np.isnan(gr.replay(a,c,w*0)[:,2:]).all())

    def test_fail_closed(self):
        for x,j in (([0.,1.,2.],3),([0.,1.,2.],-1),([0.,float("nan")],0)):
            with self.assertRaises(ValueError):
                gr.gradients(np.array([x]),np.array([j]))
        with self.assertRaisesRegex(ValueError,"singular"):
            gr.spectrum(np.zeros((5,9)))


if __name__ == "__main__":
    unittest.main()
