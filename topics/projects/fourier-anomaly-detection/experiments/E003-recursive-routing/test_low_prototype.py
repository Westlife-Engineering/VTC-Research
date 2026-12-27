"""R27, numerical and routing checks with synthetic unit vectors."""
import unittest
import numpy as np
import torch
from unittest.mock import patch
from types import SimpleNamespace
import low_prototype as lp
from frontend import P61,fit


class Low(unittest.TestCase):
    def test_matching(self):
        rng=torch.Generator().manual_seed(29)
        q=torch.nn.functional.normalize(torch.randn((17,32),generator=rng))
        bank=torch.nn.functional.normalize(torch.randn((4608,32),generator=rng))
        bank[6]=bank[2];q[0]=bank[2]
        full=lp.neighbors(q,bank,verify=True)
        self.assertEqual(full[0,:2].tolist(),[2,6])
        self.assertTrue(torch.equal(lp.winners(q,bank,verify=True),full[:,0]))
        a,n=lp.subtraction(q,bank,full[:,0],True)
        self.assertEqual(n,1)
        self.assertEqual(a.shape,(17,17))
        self.assertTrue(np.isfinite(a).all())
        # Same direction, different length. The mean norm is informative.
        x=torch.tensor([[1.,0.]])
        m=torch.tensor([[.5,0],[.6,.5]])
        self.assertEqual(int(lp.winners(x,m)),1)
        self.assertEqual(int(lp.winners(x,torch.nn.functional.normalize(m))),0)

    def test_direction(self):
        x=torch.eye(7)
        m=x.clone();m[0,1]=1;m[-1,0]=-1
        g,n=lp.direction(x,m)
        self.assertEqual(n,5)
        self.assertEqual(g[0,1],-1)
        self.assertTrue(torch.equal(g.diagonal(),torch.ones(7)))

    def test_switch_and_residual_sources(self):
        rng=np.random.default_rng(68)
        u=rng.random((12,4,576),dtype=np.float32)
        bank=SimpleNamespace(normal=u,stats={P61:fit(u)})
        gen=torch.Generator().manual_seed(77)
        q=torch.nn.functional.normalize(torch.randn((576,17),generator=gen))
        support=torch.nn.functional.normalize(torch.randn((240,17),generator=gen))
        ix=lp.neighbors(q,support,verify=True)
        residual=lp._residual_gram(q,support,ix).numpy()
        sub=support[:30]
        mean=support[50:80]*0.9
        def prepare(f,s,check):
            s.update(full=ix,small=sub,indices=lp.neighbors(q,sub,verify=True),proto=mean,
                     chosen=lp.winners(q,mean),proof={})
        with patch.object(lp,"geometry",side_effect=prepare) as w:
            for high in (False,True):
                x=rng.random((4,576),dtype=np.float32)*.1
                if high:x[:,:4]+=1.2
                f=SimpleNamespace(bank=bank,query=q,maps=x,gram=(q@q.T).numpy(),normal=support,residual=residual)
                seq={}
                for a in [lp.CHECK,*lp.ARMS]:
                    order,r=lp.pick(f,a)
                    self.assertEqual(len(set(order)),192)
                    self.assertEqual(r["branch"],"H" if high else "L")
                    seq[a]=order.tobytes()
                self.assertEqual(len(set(seq.values())),1 if high else 7)
            self.assertEqual(w.call_count,1)
