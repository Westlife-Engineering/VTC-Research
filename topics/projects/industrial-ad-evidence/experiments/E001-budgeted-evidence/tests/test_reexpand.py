"""Checks for the transient grouping, early location and shape controls."""
import itertools
import unittest
import numpy as np
import torch
from reexpand.core import Layout,Mass,Shared,Spec,attention
from reexpand.propose import own
from reexpand.inside import decision
from reexpand.score import integrate
from reviewpath.band import assignments
from spatialzoom.regions import keep


class Grouping(unittest.TestCase):
    def test_fold_identity(self):
        rng=torch.Generator().manual_seed(81)
        x=torch.randn((1,3137,384),generator=rng).half()
        priority=torch.rand(400,generator=rng)
        for k in (0,196,784):
            for rep in ("mean","phase"):
                s=Spec(3,11,k,"mix",rep)
                layout=Layout(s,"cpu")
                fine,outer,phase=layout.indices(priority)
                both=torch.cat((fine,outer.flatten()))
                torch.testing.assert_close(both.sort().values,torch.arange(3136))
                z,past=layout.fold(x,fine,outer,phase)
                self.assertEqual(z.shape,(1,1+s.length,384))
                actual=layout.unfold(z,past,fine,outer)
                self.assertTrue(torch.equal(x,actual))
                self.assertEqual(s.work,8*(784+3*k)+4*3136)

    def test_free_rank_and_phase(self):
        low=torch.tensor(np.random.default_rng(371).permutation(784)).float()
        s=Shared(3,11,98,"within","phase")
        layout=Layout(s,"cpu")
        fine,outer,phase=layout.indices(low)
        order=np.argsort(-low.numpy())[None]
        np.testing.assert_array_equal(fine.numpy(),np.where(keep(order,98))[1])
        ix=outer.numpy()[:,0]
        grid=ix//112*28+ix%56//2
        np.testing.assert_array_equal(phase.numpy(),2*(grid//28%2)+grid%2)

    def test_key_mass_equivalence(self):
        # Repeat only K/V. Queries are arbitrary, CLS is never multiplied.
        s=Mass(3,11,196)
        bias=attention(s,"cpu",torch.float64)
        self.assertEqual(tuple(bias.shape),(1,1,1,s.length+1))
        n=1+4*s.keep
        self.assertTrue((bias.view(-1)[:n]==0).all())
        rng=torch.Generator().manual_seed(370)
        q,k,v=[torch.randn(1,2,l,16,dtype=torch.float64,generator=rng) for l in (11,1373,1373)]
        def copies(t):
            return torch.cat((t[:,:,:n],t[:,:,n:].repeat_interleave(4,dim=2)),2)
        f=torch.nn.functional.scaled_dot_product_attention
        torch.testing.assert_close(f(q,k,v,attn_mask=bias),f(q,copies(k),copies(v)),atol=1.e-12,rtol=0)
        wrong=attention(Mass(3,11,196,weight="permuted"),"cpu",torch.float64)
        self.assertTrue(torch.equal(bias.sort().values,wrong.sort().values))
        self.assertEqual(float(wrong[0,0,0,0]),0.)
        self.assertFalse(torch.equal(bias,wrong))

    def test_shared_matches_unpacked(self):
        rng=torch.Generator().manual_seed(370)
        normalize=torch.nn.functional.normalize
        q=normalize(torch.randn((784,4,384),generator=rng),dim=2)
        initial,g=own(q,q[0,0],torch.zeros(784))
        for name in ("within","context"):
            torch.testing.assert_close(decision(name,q,g,None,None),initial[name])
        small=normalize(torch.randn((784,8,384),generator=rng),dim=2)
        small[:,0]=g
        excluded=torch.tensor([True]+[False]*7)
        result=decision("same",q,g,small,excluded)
        direct=1-(g[:,None]*small[:,1:]).sum(-1).amax(1)
        torch.testing.assert_close(result,direct,atol=1.e-6,rtol=0.)
        self.assertTrue((decision("same",q,g,small,~excluded).abs()<1.e-6).all())


class Conditional(unittest.TestCase):
    def test_shape_mass(self):
        alert=np.array([[1,1,1,1,1,0],[1,1,1,1,0,1]],bool)
        who=np.array([[0,0,2,2,2,0],[0,0,2,2,2,0]])
        dist=np.repeat(np.array([45,120,25,100,110,130])[:,None],4,axis=1)
        rules=assignments(alert,who,dist)
        np.testing.assert_array_equal(rules["band"],np.array([[1,0,0,1,0,0]]*2,bool))
        np.testing.assert_allclose(rules["random"],[[.5,.5,0,.5,.5,0],[1/3,1/3,0,1,0,1/3]])

    def test_m14_location_early_ties(self):
        x=np.r_[np.arange(16),16.,15.5,14.]
        scores=np.r_[np.arange(16),17.,16.,14.5]
        indices=np.arange(16,19)
        lo=np.array([[2,2],[0,3],[2,2]])
        hi=np.array([[0,2],[2,3],[1,1]])
        sizes=np.full(3,4)
        out=integrate(x,scores,lo,hi,sizes,{"neg":np.arange(16)},indices)
        measured=[]
        for group in itertools.combinations(range(16),14):
            threshold=max(scores[list(group)])
            a=scores[indices]>threshold
            locations=np.where((x[indices]-1.5>threshold)[:,None],lo,hi)
            measured.append(np.mean(a[:,None]&(2*locations>=sizes[:,None]),axis=0))
        for j,b in enumerate((512,2048)):
            self.assertAlmostEqual(out["m14_need_half"+str(b)],np.mean(measured,axis=0)[j])


if __name__=="__main__":
    unittest.main()
