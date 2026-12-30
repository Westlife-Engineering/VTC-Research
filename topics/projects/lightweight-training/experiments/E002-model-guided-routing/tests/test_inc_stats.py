"""Control-only tests for discovery statistics, votes and multiplicity."""
import unittest
import numpy as np
import torch
from e002.inc_score import cutoff,folds,binary_stats
from e002.inc_stats import bootstrap,refit,results
from e002.inc_direct import summarize
from e002.inc_weight import correction
from e002.inc_rank import choose,stable_rank,FUSION,TAILS
from e002.inc_routes import reference


class StatsTests(unittest.TestCase):
    def test_cut(self):
        self.assertEqual(cutoff(np.arange(10),.1),8.)
        self.assertEqual(cutoff([0]*9+[1,1],.1),1.)
        v=np.arange(12); n=[0]*9+[1]*3
        self.assertEqual(cutoff(n,.05),1.)
        self.assertEqual(cutoff(v,.05),11.)

    def test_refit_holds_all_copies(self):
        v=np.array([.8,.6,.2,.1,.42,1.1,.5,.5,.3])
        n=np.array([.6,.6,.2,.2,.7,.3,.3,.1,.3])
        g=np.array([0,0,1,1,1,2,3,3,3])
        w=bootstrap(4,100,98)
        table=refit(v,n,g,w,alphas=(10,20,5))
        for i,draw in enumerate(w):
            idx=np.repeat(np.arange(len(g)),draw[g])
            for k in (5,10,20):
                ph,nf,t=folds(v[idx],n[idx],g[idx],k/100)
                self.assertAlmostEqual(table["hit"+str(k)][i],float(ph.mean()))
                self.assertAlmostEqual(table["fp"+str(k)][i],float(nf.mean()))

    def test_one_observation_contributes_half_for_tie(self):
        z=np.array([.01,.02,.05,.5])
        neg=z.copy()
        g=np.array([0,0,1,1])
        r,t=binary_stats(z,neg,g)
        self.assertEqual((r["within_auc"],r["auc"],r["pair_ties"]),(.5,.5,4))

    def test_votes(self):
        d=np.zeros(576)
        d[[23,0,24,25]]=np.array([4,3,2,1])
        self.assertEqual(summarize(d,2)[1],"upper-right")
        self.assertEqual(summarize(d,4)[1],"upper-left")

    def test_reference(self):
        z=torch.randn(576,16).bfloat16()
        a,b,_=reference("pool",z,None,None)
        c,i,s=reference("repeat64",z,None,None)
        e,l,_=reference("avg64",z,None,None)
        self.assertTrue(torch.equal(i,l))
        self.assertTrue(torch.equal(c,a[s["parent"]]))
        self.assertTrue(torch.equal(c[::2].view(8,4,16)[::2].flatten(0,1),a))

    def test_fixed_k(self):
        tx={"z":torch.randn(576,8),"dev":torch.rand(8,576)}
        for mode in FUSION+TAILS:
            c=choose(mode,tx,"unit")
            self.assertEqual(list(c.shape),[24])
            self.assertTrue(torch.all(c.diff()>0))
            if mode in TAILS:
                self.assertTrue(set(tx["dev"][5].topk(4).indices.tolist())<=set(c.tolist()))

    def test_attention_mass_against_duplicated_keys(self):
        g=torch.Generator().manual_seed(19)
        q,k,v=[torch.randn(3,8,16,generator=g) for _ in range(3)]
        ref=torch.tensor([1,2,3])
        for m in (1,4,9):
            delta,b,a,error=correction(q,k,v,ref,.25,m)
            self.assertLess(float(error),1.e-6)
            for i in range(4,8):
                def exact(index):
                    logits=(q[:,i:i+1]@k[:,index].transpose(-1,-2))*.25
                    return (logits.softmax(-1)@v[:,index])[:,0]
                orig=exact(list(range(i+1)))
                many=exact(list(range(i+1))+[1,2,3]*(m-1))
                torch.testing.assert_close(orig+delta[i-4],many,atol=2.e-6,rtol=1.e-6)
            if m==1:
                self.assertEqual(int(delta.count_nonzero()),0)


if __name__=="__main__":
    unittest.main()
