import unittest

import torch

from headphase.core import ARMS,account,duplicate,select


class HeadPhase(unittest.TestCase):
    def test_phase(self):
        for side,h in ((14,4),(24,32)):
            pre=3
            x=torch.arange(h*(pre+side**2)).reshape(1,h,-1,1)
            cache=tuple((x+i,-x-i) for i in range(4))
            for a in ARMS[1:]:
                state=select(cache,pre,side,a)
                for i,((k,v),(key,val)) in enumerate(zip(state,cache,strict=True)):
                    self.assertTrue(torch.equal(k,-v))
                    self.assertTrue(torch.equal(k[:,:,:pre],key[:,:,:pre]))
                    for j in range(h):
                        grid=key[0,j,pre:,0].view(side,side)
                        if a=="mean":
                            target=sum(grid[u::2,w::2] for u in (0,1) for w in (0,1))//4
                        else:
                            pos=(int(a[1])+dict(A=0,B=j,C=i)[a[0]])%4
                            target=grid[pos//2::2,pos%2::2]
                        self.assertTrue(torch.equal(k[0,j,pre:,0],target.reshape(-1)))

    def test_storage(self):
        x=torch.randn((1,4,3+196,128),dtype=torch.half)
        cache=((x,-x),)
        self.assertEqual(account(cache,3,1,4,196)["bytes_visual"],196*4*128*4)
        for a in "ABC":
            states=[select(cache,3,14,a+str(s)) for s in range(4)]
            y=torch.cat([state[0][0][:,:,3:] for state in states],2)
            self.assertTrue(torch.equal(x[:,:,3:].sort(2).values,y.sort(2).values))
            for state in states:
                self.assertEqual(account(state,3,1,4,49)["bytes_visual"],49*4*128*4)
                dup=duplicate(state,3)[0][0]
                for s in range(4):
                    self.assertTrue(torch.equal(dup[:,:,3+s::4],state[0][0][:,:,3:]))


if __name__=="__main__":
    import os
    result=unittest.main(exit=False).result
    assert result.wasSuccessful()
    if os.environ.get("IED_OUT"):
        from common import save
        save("summary.json",dict(tests=result.testsRun))
