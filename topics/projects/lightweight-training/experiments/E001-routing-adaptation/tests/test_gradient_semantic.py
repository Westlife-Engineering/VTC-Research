"""A10c synthetic CPU checks with no training or evaluation data."""
import unittest

import numpy as np
import torch

from lt import gradient_semantic as gs


class Semantic(unittest.TestCase):
    def test_shuffled_semantics(self):
        ids = ["a","b","c",gs.NONE]
        for y in range(4):
            for perm in ([0,1,2,3],[2,3,0,1],[3,2,1,0]):
                q = dict(letters=list("ABCD"),option_ids=dict(zip("ABCD",[ids[i] for i in perm])),
                         target=perm.index(y),semantic_answer=ids[y])
                order,target = gs.semantic(q,[32,33,34,35],ids[:-1],y!=3)
                np.testing.assert_array_equal(np.asarray(perm)[order],np.arange(4))
                self.assertEqual(target,y)
                with self.assertRaisesRegex(ValueError,"binding"):
                    gs.semantic(q,[32,34,33,35],ids[:-1],y!=3)

    def test_autograd(self):
        rng = np.random.default_rng(37)
        for n in (5,9):
            x = rng.normal(size=(72,n))*3
            y = np.arange(len(x))%n
            policies,_ = gs.reconstruct(x,y)
            for mode,gradient in policies.items():
                scores = torch.tensor(x,requires_grad=True)
                loss = torch.nn.functional.cross_entropy(scores,torch.tensor(y),reduction="sum")
                for score,target in zip(scores,y):
                    active = (mode in ("negative","matched_negative") and target==n-1
                              or mode=="positive" and target!=n-1 or mode=="both")
                    if active:
                        loss = loss+gs.ng.correction(score,n-1,target!=n-1,mode=="matched_negative")
                actual, = torch.autograd.grad(loss,scores)
                np.testing.assert_allclose(gradient,actual.numpy(),atol=1e-12)

    def test_visible_reversal(self):
        x = np.array([[0.,-8.,10.],[0.,-8.,10.]])
        g,_ = gs.reconstruct(x,np.array([0,2]))
        self.assertTrue(g["ce"][0,1]>0>g["positive"][0,1])
        self.assertGreater(g["negative"][1,1],g["ce"][1,1])
        self.assertLess(g["negative"][1,0],g["ce"][1,0])
        self.assertTrue((g["both"][:,0]*g["ce"][:,0]>0).all())
        r=gs.signed(np.array([-2.,-1e-8,0.,1.]),np.array([1.,2.,0.,-1.]))
        gs.expect(r,positive=1,negative=2,zero=1,flips=3,effective_flips=2,
                  lower=1.,raise_mass=2.+1e-8,effective_neg=1,effective_pos=1)
        gs.expect(gs.signed(np.array([]),np.array([])),n=0,lower=0.,raise_mass=0.)

    def test_frequency_ties_and_exceptions(self):
        counts = np.array([0,2,2,4])
        np.testing.assert_array_equal(gs.ranks(counts),[1.,2.5,2.5,4.])
        self.assertAlmostEqual(gs.spearman(counts,-counts),-1.)
        self.assertIsNone(gs.spearman(counts,np.ones(4)))
        rare = gs.rare_types("type",counts)
        np.testing.assert_array_equal(rare,[True,True,True,False])
        q = np.array([[.7,.1,.1,.1],[.1,.2,.3,.4]])
        p = np.array([.9,.1])
        r,share,delta,predicted,agree = gs.frequency(counts,rare,p,q)
        self.assertGreater(predicted[0],0)
        self.assertLess(delta[0],0)
        self.assertFalse(agree[0])
        self.assertAlmostEqual(sum(delta),0)
        self.assertLessEqual(r["net_shift"],r["gross_shift"])
        self.assertAlmostEqual(share[0],.64)
        f = gs.frequency(counts,rare,p,q[:,::-1])[0]
        self.assertAlmostEqual(r["mean_entropy"],f["mean_entropy"])
        self.assertAlmostEqual(r["matched_total"],f["matched_total"])
        with self.assertRaisesRegex(ValueError,"denominator"):
            gs.frequency(counts,rare,np.zeros(2),q)

    def test_balances(self):
        x = np.array([[0.,0.,0.,0.],[0.,0.,0.,0.],[2.,0.,0.,0.],[0.,1.,0.,0.]])
        y = np.array([1,0,3,3])
        g,q = gs.reconstruct(x,y)
        states = np.array(["visible","visible","normal","invisible"])
        rows,rel = gs.balances({},dict(a="a",b="b",c="c"),np.ones(3,dtype=bool),states,y,g,q)
        self.assertEqual(rows[0]["code"],"c")
        gs.expect(rows[0],true_n=0,other_n=2,other_lower=.5,ce_ratio=0.)
        self.assertAlmostEqual(sum(r["negative_null"] for r in rows),rel["base_total"])
        self.assertAlmostEqual(sum(r["matched_negative_null"] for r in rows),rel["matched_total"])
        self.assertGreater(rel["matched_total"],rel["base_total"])
        self.assertAlmostEqual(sum(r["delta"] for r in rows),0.)


if __name__=="__main__":
    unittest.main()
