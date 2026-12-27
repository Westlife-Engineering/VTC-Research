import unittest
import torch
from kvbinding.pairs import decisions,PAIRS,MODES
from localresponse.core import blocks,centered,derivative,summarize,costs,rebuild,quality,replicate,COEFS


class Response(unittest.TestCase):
    def setUp(self):
        g=torch.Generator().manual_seed(31984)
        self.k,self.v=torch.randn(2,100,4,8,generator=g)

    def test_hadamard_and_jacobian(self):
        k,v=map(centered,(self.k,self.v))
        centered_k=self.k-self.k.mean(1,keepdim=True)
        centered_v=self.v-self.v.mean(1,keepdim=True)
        c=centered_k.transpose(1,2)@centered_v/4
        torch.testing.assert_close(k.transpose(1,2)@v,c)
        torch.testing.assert_close(k.transpose(1,2)@k,centered_k.transpose(1,2)@centered_k/4)
        q=torch.zeros(8,requires_grad=True)
        buf=torch.autograd.functional.jacobian(lambda x:torch.softmax(self.k[5]@x,dim=-1)@self.v[5],q)
        torch.testing.assert_close(c[5],buf.T)

    def test_nw02(self):
        ref=decisions(self.k[None,None],self.v[None,None],torch.Generator(),torch.tensor(PAIRS))
        i=costs(centered(self.k),centered(self.v)).argmin(-1)
        self.assertTrue(torch.equal(ref[MODES.index("product"),0,0],i))
        data,_=summarize(self.k,self.v)
        x=self.k[torch.arange(len(i))[:,None],torch.tensor(PAIRS)[i]]
        torch.testing.assert_close((data[0]+data[4])[:,0],x[:,:2].mean(1))
        torch.testing.assert_close((data[0]-data[4])[:,0],x[:,2:].mean(1))

    def test_objective(self):
        k,v=map(centered,(self.k,self.v))
        a,b,g,h=derivative(k,v)
        j=k.transpose(1,2)@v
        proj=a.transpose(1,2)@b
        s=torch.linalg.svdvals(j)[:,0].square()
        error=quality(k,v,a,b,g,h)
        power=error[:,0]-error[:,1]
        self.assertTrue((power<=s+1e-4).all())
        self.assertGreater(float((power/s).mean()),.99)
        torch.testing.assert_close(error[:,1],(j-proj).square().sum((1,2)),atol=1e-5,rtol=1e-5)
        for mode in ("narrow","wide","slope"):
            u,w=COEFS[mode]
            torch.testing.assert_close((u*a).transpose(1,2)@(w*b),proj)
        zeros=torch.zeros_like(k)
        self.assertTrue(all(torch.isfinite(z).all() for z in derivative(zeros,v)))

    def test_exact_rank_one(self):
        e=torch.tensor([1.,-1.,-1.,1.])[None,:,None]
        k=self.k[:,:1]+self.k[:,1:2]*e
        v=self.v[:,:1]+self.v[:,1:2]*e
        (u,w,a,b,_,_),summary=summarize(k,v)
        self.assertLess(float(summary[0,1]/summary[0,0]),1.e-5)
        q=self.k[:,:,0:1].transpose(1,2)@self.v
        out=lambda x,y:torch.softmax(q@x.transpose(1,2),dim=-1)@y
        torch.testing.assert_close(out(k,v),out(u+e[:,:2]*a,w+e[:,:2]*b),atol=1e-5,rtol=1e-5)

    def test_group_order_and_size(self):
        x=torch.arange(2*19).reshape(1,2,19,1).half()
        rows=blocks(x,3,4)
        self.assertEqual(rows[2,:,0].tolist(),[11,12,15,16])
        data,_=summarize(rows.float(),rows.float())
        for mode in ("pool","slope","mass","reverse","wide"):
            z=rebuild(((x,x),),[data],3,mode)
            t=z[0][0]
            self.assertEqual(t.shape[2],7 if mode=="pool" else 11)
            torch.testing.assert_close(t[:,:,:3],x[:,:,:3])
            self.assertEqual(replicate(z,3,4 if mode=="pool" else 2)[0][0].shape,x.shape)


if __name__=="__main__":
    from scorecard import parents
    from common import save
    result=unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromTestCase(Response))
    assert result.wasSuccessful() and result.testsRun==5
    save("summary.json",dict(inputs=parents(),passed=result.testsRun))
