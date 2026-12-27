import unittest
import torch

from kvbinding.decode import mask
from kvbinding.pairs import MODES,setup,halve,histogram,twice


class PairSelection(unittest.TestCase):
    def test_choices_and_order(self):
        gen=torch.Generator().manual_seed(1793)
        state=(tuple(torch.randn((1,3,201,5),generator=gen) for _ in range(2)),)
        plan=setup(state,5)
        self.assertEqual(histogram(plan),histogram(setup(state,5)))
        for n,mode in enumerate(MODES):
            compressed=halve(state,5,plan,mode)
            self.assertEqual(sum(histogram(plan)[mode]),147)
            for t,x in zip(state[0],compressed[0]):
                self.assertEqual(x.shape,(1,3,103,5))
                self.assertTrue(torch.equal(x[:,:,:5],t[:,:,:5]))
            for j in (1,3,12,48):
                ix=5+28*(j//7)+2*(j%7)
                for h in (0,2):
                    k,v=[x[0,h,[ix,ix+1,ix+14,ix+15]] for x in state[0]]
                    def pair_cost(a):
                        return torch.stack([(a[[0,y]]-a[[x,z]]).norm(dim=-1) for x,y,z in
                                            ((1,2,3),(2,1,3),(3,1,2))])
                    u,w=pair_cost(k),pair_cost(v)
                    r=(u*w).sum(-1)
                    s=u.square().sum(-1)
                    trial={"key":s,"value":w.square().sum(-1),"product":r,"mixed":s/s.mean()+r/r.mean()}
                    which=int(plan[1][0][n,0,h,j])
                    if mode in trial:
                        self.assertEqual(which,int(trial[mode].argmin()))
                    elif mode!="random":
                        self.assertEqual(which,n)
                    for orig,out in zip((k,v),compressed[0]):
                        expected=torch.stack([orig[[0,which+1]].mean(0),orig[[i for i in (1,2,3) if i!=which+1]].mean(0)])
                        self.assertTrue(torch.equal(expected,out[0,h,5+2*j:7+2*j]))

    def test_equal_values_can_still_lose_intergroup_mass(self):
        # The first two identical values carry different scores. A text key
        # or another group's key provides a competing value.
        keys=torch.tensor([3.,-3.,0.])
        values=torch.tensor([1.,1.,0.])
        self.assertEqual(float((keys[0]-keys[1])*(values[0]-values[1])),0.)
        original=torch.softmax(keys,0) @ values
        collapsed=torch.softmax(torch.tensor([2.,1.]).log(),0)[0]
        self.assertGreater(float(original-collapsed),.25)

    def test_multiplicity(self):
        gen=torch.Generator().manual_seed(32421)
        state=(tuple(torch.randn((1,2,103,7),generator=gen) for _ in range(2)),)
        q,k,v=[torch.randn((1,2,3,7),generator=gen) for _ in range(3)]
        def read(pair,weighted):
            a,b=pair[0]
            pad=torch.ones((1,a.size(2)+3),dtype=torch.long)
            delta=(mask(pad,3,5,98,True).float() if weighted else
                   torch.zeros((1,1,3,a.size(2)+3)))
            if not weighted:
                delta[:,:,:,-3:]=torch.full((3,3),-1e5).triu(1)
            prob=torch.softmax(q@torch.cat((a,k),2).transpose(-2,-1)/7**.5+delta,-1)
            return prob@torch.cat((b,v),2)
        self.assertLess((read(state,True)-read(twice(state,5),False)).abs().max().item(),.001)


if __name__=="__main__":
    unittest.main()
