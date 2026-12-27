"""Independent CPU checks of spatial and decision bounds, including ties."""
import unittest
import numpy as np
import torch
from peakspace.peaks import select
from smalltower.bounds import simulate
from smalltower.pairs import RULES,formula,online,cutoff_law
from smalltower.peaks import PeakBank,raster
from xcontext.attention import conditional,compose
from xcontext.fold import fold


class SmallTower(unittest.TestCase):
    def test_query_prior(self):
        g=torch.Generator().manual_seed(125)
        draw=lambda n: torch.randn(3,n,16,generator=g)
        q,k,v,sk,sv=draw(7),draw(8),draw(8),draw(11),draw(11)
        a,u=conditional(q,k,v)
        b,w=conditional(q,sk,sv)
        _,ref=conditional(q,torch.cat((k,sk),1),torch.cat((v,sv),1))
        torch.testing.assert_close(compose(torch.sigmoid(b-a),u,w),ref,atol=2.e-6,rtol=0.)
        mass=torch.rand(48,generator=g)
        bias=torch.randn(5,generator=g)
        offset=torch.randn(48,generator=g)
        weight=torch.randn(5,48,generator=g)
        x=torch.randn(19,48,generator=g)
        linear=torch.nn.functional.linear
        torch.testing.assert_close(linear(x,*fold(weight,bias,mass,offset)),linear(x*(1-mass)+offset,weight,bias))

    def test_patches(self):
        rng=np.random.default_rng(2309)
        for side in (280,336,504,588,672,784,896):
            n=side//14
            # Select directly; memory-bank feature comparisons are tested below.
            temp=object.__new__(PeakBank)
            temp.n=n//2
            ids=torch.arange(n*n)
            temp.reverse=raster(ids,n).argsort()
            temp.index=ids
            temp.x=ids%n
            temp.y=ids//n
            for seed in (np.ones(n*n),rng.integers(0,7,n*n),rng.normal(size=n*n)):
                d=torch.tensor(seed,dtype=torch.float32)
                z=raster(d,n)[None].numpy()
                for op in ("g2","far32"):
                    gold=select(z,n,op)
                    v,second,where=temp.choose(d,op)
                    self.assertEqual(float(v),gold.score[0])
                    self.assertEqual(float(second),gold.threshold[0])
                    np.testing.assert_array_equal(where.numpy(),gold.positions[0])

    def test_complete(self):
        g=torch.Generator().manual_seed(230912)
        bank=PeakBank(torch.randn(8,100,4,384,generator=g),280,tile=2)
        for q in (torch.ones(100,4,384),torch.randn(100,4,384,generator=g)):
            for op in ("g2","far32"):
                ref=bank.complete(q,op,limits=())
                a=bank.complete(q,op,limits=(1,3,8,64))
                self.assertAlmostEqual(float(ref[0]),float(a[0]),places=6)
                torch.testing.assert_close(ref[1],a[1])

    def test_tied_bounds(self):
        g=np.random.default_rng(17)
        whole=g.integers(0,90,size=(44,100,4)).astype(np.float32)/100
        local=whole+g.integers(0,15,size=whole.shape)/100
        local[0]=whole[0]=.125
        for k in ("patch","cell"):
            d=simulate(local,whole,.88,k,.0002)
            self.assertEqual(d["exact"][0],400)
            self.assertEqual(d["binary"][0],0)

    def test_strict_limits(self):
        x=np.arange(-6.,6.5,.5)
        y=-x
        grid=np.arange(-7.,7.25,.25)[:,None]
        for rule in RULES:
            pred,call=online(x,y,grid,rule)
            np.testing.assert_array_equal(pred,formula(x,y,rule)>grid)
            self.assertTrue(np.all((~call)<=((x>grid)==pred)))
        v,w=cutoff_law(np.arange(15.))
        np.testing.assert_array_equal(v,[13.,14.])
        np.testing.assert_allclose(w,[1/15,14/15])


if __name__=="__main__":
    unittest.main()
