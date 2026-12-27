import unittest
import torch
from latejoin.rebind import apply_shift,coordinates,indexer,move,KEYS


class Reassign(unittest.TestCase):
    def setUp(self):
        self.slots=[dict(n=24,ends=x,bare=[True]*4) for x in ([3,8,13,18],[5,10,15,18])]
        self.views=[dict(options=x) for x in (["x","y","z","w"],["x","w","z","y"])]
        p=torch.arange(24,dtype=torch.float32)[None,:,None].expand(2,-1,8)
        self.c,self.s=p.cos(),p.sin()
    def test_choices(self):
        self.assertEqual(len(KEYS),25)
        for a,gold in (("content",[[5,18,15,10],[3,18,13,8]]),("letter",[[5,10,15,18],[3,8,13,18]])):
            ix=coordinates(self.slots,self.views,a)
            self.assertEqual(ix[1].tolist(),gold)
    def test_rotation(self):
        dst,src=coordinates(self.slots,self.views,"content")
        i,j,dt,st,c,s=indexer(dst,src,self.c,self.s,False)
        x=torch.randn(2,5,4,8)
        y=apply_shift(x,(self.c[j,st].unsqueeze(1),self.s[j,st].unsqueeze(1)))
        z=apply_shift(x,(self.c[i,dt].unsqueeze(1),self.s[i,dt].unsqueeze(1)))
        torch.testing.assert_close(apply_shift(y,(c,s)),z)
    def test_moved(self):
        base=tuple(tuple(torch.randn(2,3,24,8) for k in range(2)) for j in range(3))
        full=tuple(tuple(torch.randn(2,3,24,8) for k in range(2)) for j in range(3))
        for a in ("own","letter","content"):
            dst,src=coordinates(self.slots,self.views,a)
            idx=indexer(dst,src,self.c,self.s,a=="own")
            for what in ("both","k","v","raw","copy"):
                c=move(full,base,idx,what)
                for h,b in enumerate(c):
                    for k,m in enumerate(b):
                        self.assertEqual(m.shape,(2,3,23,8))
                        if k==0 and what not in ("v","raw") and a!="own":
                            continue
                        expected=base[h][k][:,:,:-1].clone()
                        for i in range(2):
                            u=i if a=="own" else 1-i
                            for j,l in zip(dst[i],src[i]):
                                if what==("k" if k else "v"):
                                    continue
                                if what=="copy":
                                    expected[i,:,j]=full[h][k][u,:,l]
                                else:
                                    expected[i,:,j]+=full[h][k][u,:,l]-base[h][k][u,:,l]
                        torch.testing.assert_close(m,expected)


if __name__=="__main__":
    from common import save
    from scorecard import parents
    r=unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromTestCase(Reassign))
    assert r.wasSuccessful() and r.testsRun==3
    save("summary.json",dict(inputs=parents(),passed=r.testsRun))
