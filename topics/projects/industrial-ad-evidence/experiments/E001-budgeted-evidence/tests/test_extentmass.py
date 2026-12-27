"""PI. The causal correction is exact for adjacent tied copies under a position-preserving decoder."""
import math
import unittest
import torch

from extentmass.design import matrix


class CausalMass(unittest.TestCase):
    def inputs(self):
        indices = torch.tensor([1]*4+[2]*49+[1]*7)
        base = torch.arange(len(indices)).repeat_interleave(indices)
        group = torch.tensor([-1]*4+list(range(49))+[-1]*7)[base][None]
        return base,group,torch.tensor([len(base)-8]),torch.ones_like(group)

    def test_prefix_equivalence(self):
        base,group,last,pad = self.inputs()
        generator = torch.Generator().manual_seed(2712)
        mat = matrix("cancel",group,last,pad,len(base),torch.float64)[0,0]
        h = torch.randn(60,11,generator=generator,dtype=torch.float64)
        twin = h[base].clone()
        ref = torch.triu(torch.full((60,60),-float("inf"),dtype=h.dtype),1)
        def step(z,b,x):
            q,k,v = [z@w for w in x]
            return (q@k.T/math.sqrt(11)+b).softmax(-1)@v+.2*z
        for _ in range(4):
            weights = .31*torch.randn((3,11,11),generator=generator,dtype=h.dtype)
            h,twin = step(h,ref,weights),step(twin,mat,weights)
            torch.testing.assert_close(h[base],twin,atol=1e-10,rtol=1e-10)

    def test_mask_and_incremental(self):
        base,group,last,pad = self.inputs()
        # Non-neighboring repeats. A query right after the first copy still sees unit weight.
        group[0,4:102] = torch.arange(49).repeat(2)
        a = matrix("balance",group,last,pad,len(base),torch.float64)[0,0]
        self.assertEqual(a[52,4],0.)
        self.assertEqual(a[53,4],-math.log(2))
        self.assertEqual(a[53,53],-math.log(2))
        self.assertEqual(a[53,5],0.)
        self.assertLess(a[52,53],-1e30)
        extra = torch.nn.functional.pad(pad,(0,2),value=1)
        extra[0,105] = 0
        b = matrix("balance",group,last,extra,1,torch.float64)[0,0,0]
        self.assertEqual(b[4],-math.log(2))
        self.assertLess(b[105],-1e30)
        self.assertEqual(b[-1],0.)

    def test_two_windows(self):
        base,group,last,pad = self.inputs()
        n = len(base)
        masks = [matrix(k,group,last,pad,n,torch.float32)[0,0] for k in ("boost","prefix","read")]
        i,j = torch.tril_indices(n,n)
        torch.testing.assert_close(masks[0][i,j],masks[1][i,j]+masks[2][i,j])
        self.assertEqual(masks[1][-1,4].item(),0.)
        self.assertAlmostEqual(masks[2][-1,4].item(),math.log(2),places=6)

    def test_three_prefix_windows(self):
        idx = torch.tensor([[-1,-1,0,1,-1,-1,-1,-1,-1,-1],
                            [-1,-1,-1,-1,-1,-1,0,1,-1,-1]])
        visual = torch.tensor([[False,False,True,True,False,False,True,True,False,False]]).expand(2,-1)
        def get(k,n=10):
            return matrix(k,idx,torch.tensor([7,7]),torch.ones_like(idx),n,torch.float64,visual)[:,0]
        i,j = torch.tril_indices(10,10)
        names = ("own","other","separator")
        self.assertTrue(torch.equal(get("prefix")[:,i,j],sum(get(k)[:,i,j] for k in names)))
        for key in names[1:]:
            self.assertFalse(get(key)[1,i,j].any())
        for key in names:
            self.assertFalse(get(key,1).any())
        self.assertEqual(get("other")[0,6,3].item(),math.log(2))
        self.assertEqual(get("separator")[0,4,2].item(),math.log(2))
