import unittest
import torch
import numpy as np
from evidence.memory import pool,reference_distance
from windows.local import distance,lattice,rank,take
from windows.policies import selected
from vision.grid import neighbors


class Local(unittest.TestCase):
    def test_lattice(self):
        cells=lattice("cpu")
        order=rank(torch.zeros(576),cells)
        self.assertEqual(order.tolist(),list(range(36)))
        self.assertEqual(cells[35,-1],575)
        self.assertEqual(take(torch.arange(2304),torch.tensor([3,1])).tolist(),list(range(192,256))+list(range(64,128)))
        keep=selected(order[None].numpy(),cells.numpy(),9)
        np.testing.assert_array_equal(np.nonzero(keep[0])[0],np.sort(cells[:9].flatten().numpy()))

    def test_d12(self):
        from windows.runtime import block_bank
        from windows.halo import pack
        torch.manual_seed(74)
        base=torch.randn(8,576,4,1280)
        one,two=block_bank(base),pack(base)
        self.assertEqual(one.mask.shape,(36,16,36))
        for ids in (torch.tensor([0,12,35,32]),None):
            x=torch.randn(36 if ids is None else len(ids),64,1280)
            self.assertTrue(torch.equal(one.lookup(x,ids),two.lookup(x,ids)))

    def test_global_selected_rows(self):
        from types import SimpleNamespace
        from windows.early import put,global_query
        from kernels.packed import _step
        torch.manual_seed(81)
        width=16
        block=SimpleNamespace(attn=SimpleNamespace(num_heads=2,qkv=torch.nn.Linear(width,3*width),
                                                   proj=torch.nn.Linear(width,width)),
                              norm1=torch.nn.LayerNorm(width),norm2=torch.nn.LayerNorm(width),
                              mlp=torch.nn.Linear(width,width))
        x=torch.randn(2304,width)
        angles=torch.randn(2304,8)
        rot=(angles.cos(),angles.sin())
        ids=torch.tensor([1,5,35])
        whole=put(x,ids,take(x,ids))
        self.assertTrue(torch.equal(whole,x))
        full=_step(block,x,rot,None)
        selected=global_query(block,whole,rot,ids)
        torch.testing.assert_close(selected,take(full,ids),rtol=1e-5,atol=1e-6)

    def test_distance(self):
        torch.manual_seed(42)
        far=neighbors(112,"cpu")
        x=torch.randn(16,4,1280)
        bank=torch.nn.functional.normalize(torch.randn(8,16,4,1280),dim=-1)
        expect=pool(reference_distance(torch.nn.functional.normalize(x,dim=-1),bank,far))[2]
        torch.testing.assert_close(distance(x,bank,far),expect)
        subset=torch.tensor([6,7,9])
        torch.testing.assert_close(distance(x[subset],bank,far,subset),expect[subset])


    def test_context_means(self):
        from windows.kv import background,window_mean,replace,compact,attention_mask
        import torch.nn.functional as F
        torch.manual_seed(105)
        ids=torch.tensor([2,4,5,9,10,19,27,33,35])
        rest=background(ids)
        self.assertEqual(len(rest),27)
        self.assertEqual(sorted(torch.cat((rest,ids)).tolist()),list(range(36)))
        q=torch.randn(1,1,7,8,dtype=torch.double)
        k,v=torch.randn(2,2304,1,8,dtype=torch.double).float().double()
        def repeat(t):
            avg=window_mean(t,rest)
            return replace(t,avg[:,None].expand(-1,64,-1,-1),rest).view(1,1,2304,8)
        def brief(t):
            return compact(t,ids,rest,5).view(1,1,608,8)
        bias=attention_mask(576,27,"cpu",torch.double)
        a=F.scaled_dot_product_attention(q,repeat(k),repeat(v))
        b=F.scaled_dot_product_attention(q,brief(k),brief(v),bias)
        torch.testing.assert_close(a,b,rtol=1e-12,atol=1e-13)

    def test_actions(self):
        from windows.allocation import allocate,scales,shuffle
        x=np.arange(36,dtype=float)
        z=np.stack((x,x,x),axis=1)
        cfg=scales(z,x)
        out=allocate(z,x,cfg)
        self.assertEqual(out["spread"].tolist(),[0]*8+[1]*4+[2]*24)
        self.assertEqual(out["border"].tolist(),[0]*4+[1]*8+[2]*4+[0]*20)
        for a in out.values():
            b=shuffle(a,22,10)
            for sl in (slice(0,16),slice(16,22),slice(22,None)):
                np.testing.assert_array_equal(np.sort(a[sl]),np.sort(b[sl]))


if __name__=="__main__":
    unittest.main()
