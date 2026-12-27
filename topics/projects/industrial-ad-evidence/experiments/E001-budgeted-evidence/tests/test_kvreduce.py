"""Cache accounting, weights, causality and the identical-key limit without a checkpoint."""
import unittest
import torch

from kvreduce.core import compact,expand,mask,order,storage


class CachedAttention(unittest.TestCase):
    def test_pixel_order(self):
        for repeat in (True,False):
            idx = order("cpu",repeat)
            self.assertEqual(idx.shape,(49,4))
            self.assertEqual(idx.flatten().sort().values.tolist(),list(range(196)))
            for i,row in enumerate(idx):
                base = 4*i if repeat else i//7*28+2*(i%7)
                self.assertEqual(row.tolist(),[base+j for j in ((0,1,2,3) if repeat else (0,1,14,15))])

    def test_cache_footprint(self):
        pre = 5
        x = torch.arange((pre+196)*2).view(1,1,pre+196,2).half()
        a = ((x,x.clone()),)
        for rep in (True,False):
            for how in ("first","last","mean"):
                b = compact(a,pre,rep,how)
                self.assertEqual(storage(b,pre)["visual_bytes"]*4,storage(a,pre)["visual_bytes"])
                self.assertEqual(storage(b,pre)["storage"],storage(b,pre)["all_bytes"])
                self.assertTrue(torch.equal(b[0][0][:,:,:pre],x[:,:,:pre]))
                for j,idx in enumerate(order("cpu",rep)):
                    block = x[0,0,idx+pre]
                    want = {"first":block[0],"last":block[-1],"mean":block.float().mean(0).half()}[how]
                    self.assertTrue(torch.equal(b[0][0][0,0,j+pre],want))

    def test_duplicate_mass(self):
        pre = 5
        gen = torch.Generator().manual_seed(2087)
        a = tuple(torch.randn((1,2,pre+49,6),generator=gen).half() for i in range(2))
        b = expand((a,),pre)[0]
        self.assertTrue(all(torch.equal(x,y) for x,y in zip(compact((b,),pre,True)[0],a)))
        q = torch.randn((1,2,4,6),generator=gen).float()
        k,v = (torch.randn((1,2,4,6),generator=gen) for _ in range(2))
        def run(z,weighted,tail):
            n = z[0].size(2)
            pad = torch.ones((1,n+4),dtype=torch.long)
            pad[0,-2] = 0
            m = mask(pad,tail,pre,n-pre,weighted).float()
            self.assertTrue((m[...,-2]<-1.e3).all())
            if tail==4:
                self.assertTrue((m[...,0,-1]<-1.e3).all())
            key = torch.cat((z[0].float(),k),dim=2)
            val = torch.cat((z[1].float(),v),dim=2)
            return torch.softmax((q[:,:,-tail:]@key.transpose(2,3))/6**.5+m,dim=-1)@val
        for t in (1,4):
            target = run(b,False,t)
            self.assertLess((target-run(a,True,t)).abs().max().item(),.001)
            self.assertGreater((target-run(a,False,t)).abs().max().item(),.01)


if __name__=="__main__":
    unittest.main()
