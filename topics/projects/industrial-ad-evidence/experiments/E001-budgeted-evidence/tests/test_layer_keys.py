"""CPU-only tests for the two-field search and asymmetric scheduling."""
import unittest
import numpy as np
import torch
import torch.nn.functional as F
from reexpand.blend_bank import FieldBank
from reexpand.cross_times import H,L,Time,change,keys,configs
from reexpand.key_weight import Mode,ranks,weights
from reexpand.progressive import CONFIGS,work
from reexpand.streamline import contract,restore
from smalltower.peaks import PeakBank,raster


class Fields(unittest.TestCase):
    def setUp(self):
        gen=torch.Generator().manual_seed(6272)
        self.keys=[F.normalize(torch.randn((8,16,4,384),generator=gen),dim=-1) for _ in range(2)]
        self.q=[F.normalize(torch.randn((64,384),generator=gen),dim=-1) for _ in range(2)]
        self.banks=[PeakBank(a,112,tile=2) for a in self.keys]

    def test_nearest_same_image_not_same_key(self):
        a,b=(FieldBank(self.banks,method) for method in ("map","image"))
        sims=[q@bank.keys.T for q,bank in zip(self.q,self.banks,strict=True)]
        per=[t.view(64,16,8,4).amax((1,3)) for t in sims]
        loose=1-.5*sum(x.amax(1) for x in per)
        joint=1-.5*sum(per).amax(1)
        locked=1-.5*sum(sims).amax(1)
        self.assertTrue(torch.all(loose<=joint+1.e-6) and torch.all(joint<=locked+1.e-6))
        self.assertGreater(int((joint-loose>1.e-5).sum()),1)
        for field,target in ((a,loose),(b,joint)):
            actual=field.whole(torch.cat(self.q))
            torch.testing.assert_close(actual,target)
            self.assertTrue(torch.all(field.bound(*self.q)>=actual-1.e-6))
            actual_score,pair,n,k=field.complete(*self.q,limits=(8,32))
            score,_,ids=field.choose(actual,"far32")
            self.assertTrue(torch.equal(pair,ids))
            self.assertEqual(n,(8,40,104)[k-1])
            torch.testing.assert_close(actual_score,score)

    def test_ambiguous_ties_force_fallback(self):
        q=[torch.zeros_like(x) for x in self.q]
        for method in ("image","map"):
            field=FieldBank(self.banks,method)
            value,pair,n,k=field.complete(*q,limits=(8,32))
            self.assertEqual((float(value),n,k),(1.,104,3))
            self.assertEqual(pair.tolist(),[0,1])
            perm=raster(torch.arange(64),8)
            tab=torch.arange(64)[:,None].expand(-1,9)
            torch.testing.assert_close(field.local(*q,pair,(tab,perm)),torch.ones(2,9))

    def test_certified_exits(self):
        # Each patch has an identical key in its tile. Hide only two queries.
        for method in ("image","map"):
            x=[bank.keys.view(16,8,4,384)[:,0].reshape(64,384).clone() for bank in self.banks]
            for y in x:
                y[[3,35]]=0.
            value,pair,n,k=FieldBank(self.banks,method).complete(*x,limits=(8,32))
            self.assertEqual((float(value),n,k),(1.,8,1))
            self.assertEqual(set(pair.tolist()),set(raster(torch.arange(64),8).argsort()[[3,35]].tolist()))


class Widths(unittest.TestCase):
    def test_roundtrip_both_directions(self):
        gen=torch.Generator().manual_seed(6705)
        source=torch.randn((1,3137,384),generator=gen)
        for start,end in ((L,H),(H,L)):
            z,archive=contract(source,784,start)
            z=z+torch.randn(z.shape,generator=gen)*.12
            full=restore(z,[archive],start)
            active,other=change(z,archive,start,end)
            torch.testing.assert_close(restore(active,[other],end),full)
            torch.testing.assert_close(keys(z,archive,start,"H" if end==H else "L"),active)
            repeated=keys(z,archive,start,"R")
            self.assertEqual(repeated.shape,(1,785+3*H,384))
            block=repeated[:,1+4*L:1+4*H].reshape(1,H-L,4,384)
            actual=full[:,1+4*L:1+4*H].reshape(1,H-L,4,384)
            torch.testing.assert_close(block,actual.mean(2,keepdim=True).expand_as(block))

    def test_equal_priors(self):
        for q in (L,H):
            all_weights=[]
            for key in ("next","tail","spread"):
                k,b=weights(Mode(q,key,0))[0]
                self.assertEqual(k,"L")
                self.assertEqual(len(np.unique(ranks(key))),196)
                self.assertTrue(np.all(b[:1+4*L]==0))
                all_weights.append(np.exp(b).sum())
            _,a=weights(Mode(q,"wide",0))[0]
            _,b=weights(Mode(q,"fine",0))[0]
            _,zero=weights(Mode(q,"zero",-1))[0]
            np.testing.assert_allclose(all_weights,np.exp(a).sum())
            self.assertAlmostEqual(float(np.exp(b).sum()),float(np.exp(zero).sum()))
            np.testing.assert_allclose(np.exp(b[1+4*L:1+4*H]).reshape(-1,4).sum(1),1.)

    def test_schedules(self):
        self.assertEqual(len(set(configs())),22)
        a=Time("HL","LH")
        b=Time("HL","HL")
        self.assertEqual(a.projection,b.projection)
        self.assertGreater(b.attention_cost,a.attention_cost)
        for c in CONFIGS:
            self.assertEqual(work(c,(11,))["positions"],c.depth_cost)
            self.assertEqual(work(c,(10,11))["pairs"],c.attention_cost)
            self.assertEqual(work(c,(11,12))["positions"]-c.depth_cost,784+3*c.ks[-1])


if __name__=="__main__":
    unittest.main()
