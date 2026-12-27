"""CPU checks independent of any model or image."""
import unittest
import torch
from learnmerge.pooling import Fusion,from_state
from learnmerge.fit import order,objective,TRAIN,DEV,EPOCHS
from attentionqa.mass import representation


class TestFusion(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31)
        self.x = torch.randn(3,196,13)
        self.net = Fusion()

    def test_zero_and_parent(self):
        y,i = self.net(self.x.half())
        for j,v in enumerate(self.x.half()):
            a,b = representation(v,"mean")
            self.assertTrue(torch.equal(y[j],a))
            self.assertTrue(torch.equal(i,b))
        weights = {k:t.tolist() for k,t in self.net.state_dict().items()}
        self.assertTrue(torch.equal(y,from_state(weights,"cpu")(self.x.half())[0]))

    def test_equivariance(self):
        for v in self.net.parameters():
            v.data.normal_(mean=0,std=.15)
        x = self.x.reshape(3,49,4,-1)
        y = self.net.fuse(x)
        s = torch.randint(0,2,(13,)).float()*2-1
        ix = torch.randperm(13)
        torch.testing.assert_close(y,self.net.fuse(x[:,:,[1,0,3,2]]))
        torch.testing.assert_close((y*s)[:,:,ix],self.net.fuse((x*s)[:,:,:,ix]))
        torch.testing.assert_close(y.repeat(1,1,2),self.net.fuse(x.repeat(1,1,1,2)))

    def test_zero_rows(self):
        x = self.x*0
        y = self.net(x)[0]
        self.assertTrue(torch.equal(y,torch.zeros_like(y)))
        y.mean().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in self.net.parameters()))

    def test_pair(self):
        x = torch.randn(4,3,12,8)
        b = torch.randn(1,3,12,8)
        self.assertGreater(float(objective(x+b,x,"state")),0)
        self.assertLess(float(objective(x+b,x,"change")),1e-10)

    def test_disjoint_epoch(self):
        seq = order()
        self.assertFalse(set(TRAIN)&set(DEV))
        self.assertEqual(len(seq),EPOCHS*len(TRAIN)*8)
        for p in TRAIN:
            for z in range(EPOCHS):
                use = [i for a,b,t,x in seq if b==p and a==z for i in x]
                self.assertEqual(sorted(use),list(range(16)))
