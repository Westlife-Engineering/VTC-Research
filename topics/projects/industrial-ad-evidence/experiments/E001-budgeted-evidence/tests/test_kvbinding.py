"""Check attention equalities before allowing numerical tolerance in model runs."""
import unittest
import torch

from kvbinding.core import transform,MODES
from kvreduce.core import order


class Pairing(unittest.TestCase):
    def test_indices(self):
        pre=5
        key=torch.arange(201*4).reshape(1,2,201,2).half()
        state=((key,-key),)
        for rep in (False,True):
            idx=order("cpu",rep)
            for name,ops in MODES.items():
                got=transform(state,pre,rep,name)
                for x,y,op in zip(state[0],got[0],ops,strict=True):
                    self.assertTrue(torch.equal(x[:,:,:pre],y[:,:,:pre]))
                    g=x[:,:,pre+idx]
                    if op=="avg":
                        expect=g.float().mean(3,keepdim=True).half().expand_as(g)
                    elif op=="raw":
                        expect=g
                    else:
                        expect=g.flip(3) if op==3 else g[:,:,:,[1,0,3,2] if op==1 else [2,3,0,1]]
                    self.assertTrue(torch.equal(y[:,:,pre+idx],expect))

    def test_attention(self):
        gen=torch.Generator().manual_seed(20261227)
        for rep in (False,True):
            key,val=(torch.randn((1,3,201,6),generator=gen) for _ in range(2))
            q=torch.randn((1,3,7,6),generator=gen)
            def attend(name):
                (k,v),=transform(((key,val),),5,rep,name)
                return torch.softmax(q@k.transpose(-2,-1)/6**.5,dim=-1)@v
            self.assertTrue(torch.allclose(attend("k"),attend("kv"),atol=1e-6))
            self.assertTrue(torch.allclose(attend("intact"),attend("joint"),atol=1e-6))
            self.assertFalse(torch.allclose(attend("intact"),attend("v")))
            got=sum(attend(n) for n in ("intact","across","down","diagonal"))/4
            self.assertTrue(torch.allclose(got,attend("v"),atol=1e-6))


if __name__=="__main__":
    unittest.main()
