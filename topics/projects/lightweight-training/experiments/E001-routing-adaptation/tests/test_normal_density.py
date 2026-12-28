import unittest

import numpy as np
import torch
from torch.nn import functional as F

from lt import normal_density as nd
from lt import normal_density_score as score
from lt.routes import Routes


def address(y,x):
    return 4*(16*(y//2)+x//2)+2*(y%2)+x%2


class NormalDensity(unittest.TestCase):
    def test_grid(self):
        r=F.normalize(torch.randn(1024,11,generator=torch.Generator().manual_seed(12)),dim=1)
        dx,dy=nd.derivatives(r)
        for y,x in [(0,0),(0,16),(31,31),(29,16),(16,15),(22,23)]:
            i=address(y,x)
            for actual,uy,ux in ((dx,0,1),(dy,1,0)):
                a=address(max(0,y-uy),max(0,x-ux))
                b=address(min(31,y+uy),min(31,x+ux))
                diff=(r[b]-r[a])/(1 if i in (a,b) else 2)
                torch.testing.assert_close(actual[i],diff-r[i].dot(diff)*r[i])
                self.assertLess(abs(actual[i].dot(r[i])),1e-6)

    def test_rank_and_cap(self):
        u=torch.tensor([[.2,.3,.4],[2.,0,.1],[1.,1.,0],[1.,0.,0.],[0.,0.,1.]])
        x=torch.tensor([[1.,0.,0.]]).repeat(5,1)
        y=torch.tensor([[0.,1.,0.]]).repeat(5,1)
        y[2]=x[2]
        y[3]=x[3]=0
        torch.testing.assert_close(nd.gain(u,x,y),torch.tensor([.065,1.5,.5,0.,0.]))
        a,b=nd.displacement(u,x,y)
        self.assertLessEqual(float((a*a+b*b).max()),1.)

    def test_independent_solve(self):
        gen=torch.Generator().manual_seed(42)
        u,x,y=torch.randn(3,128,31,generator=gen).unbind()
        u=3*u
        gram=torch.stack([x,y],dim=2).double()
        t=torch.linalg.lstsq(gram,u.double().unsqueeze(2)).solution
        t=t/torch.linalg.vector_norm(t,dim=1,keepdim=True).clamp_min(1)
        fit=(gram@t).squeeze(2)
        expected=.5*(u.double().square()-(u.double()-fit).square()).sum(1)
        torch.testing.assert_close(nd.gain(u,x,y),expected.float(),rtol=1e-5,atol=1e-5)

    def test_one_shot(self):
        gen=torch.Generator().manual_seed(31)
        def item():
            return dict(hw=(16,16),z=torch.randn(256,10,generator=gen),
                        h16=torch.randn(256,4,24,generator=gen).bfloat16())
        q,r=item(),item()
        pair=Routes(q,[r])
        maps,diag=nd._estimate(pair,True)
        self.assertTrue((maps["tangent"]<=maps["wide"]+1e-6).all())
        self.assertTrue(torch.equal(nd.tangent_evidence(pair)[1],maps["tangent"]))
        for k in (16,64):
            slot=nd.tangent_slot(pair,k)
            expected=maps["tangent"].argsort(stable=True,descending=True)[:k].sort().values
            self.assertTrue(torch.equal(slot["idx"],expected))
            self.assertTrue(torch.equal(slot["z"],q["z"][expected]))
        with self.assertRaises(ValueError):
            nd.tangent_evidence(Routes(q,[r,r]))
        with self.assertRaises(ValueError):
            nd.tangent_slot(pair,32)

    def test_pairs(self):
        p=np.array(list("aaaaabbb"))
        c=np.array([1,1,1,2,2,1,1,2])
        v=np.array([1,0,0,1,0,1,0,1],bool)
        s=np.array([1,1,0,0,1,2,1,1])
        r=score.compare_groups(v,~v,p,c,s)
        self.assertEqual(len(r),3)
        self.assertEqual([v["auc"] for v in r.values()],[.75,0.,1.])
        w=np.array([[1,1],[2,0],[0,2]])
        np.testing.assert_allclose(score.estimate([.75,0.,1.],[0,0,1],w),[1.75/3,.375,1.])


if __name__=="__main__":
    unittest.main()
