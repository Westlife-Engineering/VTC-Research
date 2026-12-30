"""Adversarial tests of C8 mass, scope and the paired difference."""
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from e002 import inc_marginal_op as op, inc_marginal_stats as s


class Mass(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(45)

    def test_margins(self):
        a = torch.rand(2,4,6,8,dtype=torch.double)
        a[0,0] = 0
        a[1,:,1] *= 1e-10
        a[1,2,2] = 0
        for b in op.ARMS:
            t = op.rearrange(a,b)
            self.assertTrue((t>=0).all())
            for axis in (-1,-2):
                torch.testing.assert_close(a.sum(axis),t.sum(axis),rtol=1.e-13,atol=1.e-14)
            if b=="a":
                self.assertIs(a,t)
            elif b=="i":
                mass = t[1,0].sum(-1,keepdim=True)
                torch.testing.assert_close(t[1,0]/mass,(a[1,0].sum(0)/a[1,0].sum()).expand(6,8))

    def test_stable_transfer(self):
        # Equal mass at rows 0 and 2. Zero is paired with row 3.
        a = torch.diag(torch.tensor([2.,5.,2.,1.,0.,4.]))
        expected = a.clone()
        expected[[0,2]] = expected[[2,0]]
        expected[1] = torch.tensor([0.,1.,0.,0.,0.,4.])
        expected[5] = torch.tensor([0.,4.,0.,0.,0.,0.])
        torch.testing.assert_close(op.rearrange(a,"s"),expected)
        with self.assertRaises(ValueError):
            op.rearrange(a[1:],"s")

    def test_independent_oracle(self):
        # Direct full precision source attention. Compare the writer against a complete matmul.
        q = torch.randn(1,4,21,8)
        k,v = torch.randn(2,1,2,21,8)
        key,val = [a.double().repeat_interleave(2,dim=1) for a in (k,v)]
        logits = q.double()@key.transpose(-1,-2)/(8**.5)
        valid = torch.ones(21,21,dtype=torch.bool).tril()
        probs = logits.masked_fill(~valid,-torch.inf).softmax(-1)
        stock = (probs@val).transpose(1,2).float()
        u,end = 11,19
        for mode in op.ARMS:
            out,dose,untouched = op.layer(stock,q,k,v,1,9,u,end,mode,valid[u:end,:end],True)
            self.assertTrue(untouched)
            ref = probs.clone()
            for h in range(4):
                x = ref[0,h,u:end,1:9]
                z = x.clone()
                a = x.sum(dim=-1)
                if mode=="i":
                    x.copy_(torch.outer(a,z.sum(0))/a.sum())
                if mode=="s":
                    ids = np.argsort(a.numpy(),kind="stable")
                    for i,j in ids.reshape(-1,2):
                        x[i] = (a[i]/a[j])*z[j]
                        x[j] = z[i]+(1-a[i]/a[j])*z[j]
            truth = (ref@val).transpose(1,2)
            torch.testing.assert_close(out.double(),truth,atol=1.e-6,rtol=1.e-5)
            self.assertEqual(torch.equal(stock,out),mode=="a")
            op.validate(dose.repeat(28,1),mode,True)

    def test_fails_closed(self):
        d = torch.zeros(28,len(op.MEASURES))
        d[:,0] = .3
        op.validate(d,"a",False)
        for key in ("row_error","column_error_per_row","sum_error","direct_max","changed"):
            y = d.clone()
            y[:,op.MEASURES.index(key)] = .01
            with self.assertRaises(ValueError):
                op.validate(y,"a",False)
        with self.assertRaises(ValueError):
            op.validate(d,"i",False)

    def test_restore_on_abort(self):
        table = op.engine.ALL_ATTENTION_FUNCTIONS
        old = table[op.engine.ATTENTION_NAME]
        pack = SimpleNamespace(embeds=torch.empty(1,800,1),query_rows=torch.arange(589,781),
                               ref_rows=torch.arange(4,580))
        with self.assertRaisesRegex(RuntimeError,"abort"):
            with op.mixed(SimpleNamespace(n_layers=28),pack,"a",True):
                self.assertIsNot(table[op.engine.ATTENTION_NAME],old)
                raise RuntimeError("abort")
        self.assertIs(table[op.engine.ATTENTION_NAME],old)


class Direction(unittest.TestCase):
    def setup_cases(self):
        ids = ("i","j","k")
        pairs = {i:dict(product=i,batch="a",camera="C1",bin="tiny",code="QS",anchor="R2",same_p=1) for i in ids}
        rows,old = [],{}
        for i in ids:
            for m in s.d.MODELS:
                for g in s.d.REGIONS:
                    for a in s.d.ARMS:
                        for k in s.DONORS:
                            for b in s.MODES:
                                v = float(g=="t" and a=="r" and k in "ac" and m=="ad")
                                v *= dict(a=1,i=.1,s=.9)[b]
                                t = v,-v,*([0]*8)
                                if b=="a":
                                    old[i,m,g,a,k+k] = t
                                rows.append(dict(pairs[i],pair_id=i,model=m,region=g,arm=a,donor=k,mode=b,
                                                 v=v,n=-v,**dict.fromkeys(s.d.FLAGS,0)))
        return pairs,old,rows

    def test_contrasts(self):
        pairs,old,rows = self.setup_cases()
        a = s.summarize(pairs,s.index(rows,(pairs,old)),draws=15)
        for z in a["main"]:
            if z["model"]=="ad" and z["contrast"]=="a-s" and z["metric"]=="D":
                self.assertAlmostEqual(z["value"],0. if z["term"]=="P" else .2)
        self.assertTrue(all(z["dose_effect"]==int(z["model"]=="ad") for z in a["decision"]))
        self.assertTrue(all(z["both_sides"]==int(z["model"]=="ad") for z in a["decision"]))
        self.assertFalse(any(z["model"]=="ad-qwen" and z["metric"]=="D" for z in a["main"]))

    def test_parent(self):
        pairs,old,rows = self.setup_cases()
        for bad in (rows[:-1],rows+[rows[0]],[dict(rows[0],v=-.1)]+rows[1:],[dict(rows[0],camera="C2")]+rows[1:]):
            with self.assertRaises(ValueError):
                s.index(bad,(pairs,old))


if __name__=="__main__":
    unittest.main()
