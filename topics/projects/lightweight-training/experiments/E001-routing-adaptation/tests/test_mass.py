import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from lt.mass import intervention, mask, multiplicity, repeat_packed, repeat_layout


def example(n, d=8):
    return torch.randn(n,d,dtype=torch.double),torch.arange(n).expand(3,-1),[1,2],[(1,3),(5,7)]


def spec(a=4.,b=1.,scope='all'):
    return torch.full((2,),a,dtype=torch.double).log(),float(torch.tensor(b,dtype=torch.double).log()),scope


class TestAttentionMass(unittest.TestCase):
    def test_no_future_keys_zero_matches(self):
        torch.manual_seed(3)
        batch=[example(10),example(8)]
        additive=mask(batch,spec(1.))
        x=torch.randn(2,3,10,8,dtype=torch.double)
        ref=F.scaled_dot_product_attention(x,x,x,is_causal=True)
        act=F.scaled_dot_product_attention(x,x,x,attn_mask=additive)
        torch.testing.assert_close(ref,act)
        self.assertTrue(torch.all(additive[:,:,2,3:]< -1e25))
        changed=mask(batch,spec())
        self.assertTrue(torch.all(changed[:,:,5,6]< -1e25))
        self.assertEqual(float(changed[1,0,7,5].exp()),4.)
        self.assertEqual(float(changed[1,0,8,5]),0.)

    def test_tail_and_inner(self):
        t=example(12)
        a,b,c=(mask([t],spec(scope=x)) for x in ['tail','inner','all'])
        before=mask([t],spec(1.))
        self.assertTrue(torch.equal(a[:,:,:7],before[:,:,:7]))
        self.assertTrue(torch.equal(b[:,:,7:],before[:,:,7:]))
        self.assertTrue(torch.equal(c[:,:,:7],b[:,:,:7]))
        self.assertTrue(torch.equal(c[:,:,7:],a[:,:,7:]))

    def test_repeat_equivalence_only_for_one_layer_late_queries(self):
        x,p,o,s=example(12)
        xx,pp,oo,ss=repeat_packed((x,p,o,s))
        self.assertEqual(len(xx),18)
        self.assertEqual(ss,[(1,3),(5,13)])
        self.assertEqual(oo,o)
        torch.testing.assert_close(pp[:,5:9],p[:,5:6].expand(3,4))
        torch.testing.assert_close(xx[13:],x[7:])
        one=x[None,None]
        shadow=xx[None,None]
        a=F.scaled_dot_product_attention(one,one,one,attn_mask=mask([(x,p,o,s)],spec()))
        b=F.scaled_dot_product_attention(shadow,shadow,shadow,is_causal=True)
        torch.testing.assert_close(a[:,:,7:],b[:,:,13:])
        self.assertFalse(torch.allclose(a[:,:,5],b[:,:,5]))
        aa=F.scaled_dot_product_attention(a,a,a,attn_mask=mask([(x,p,o,s)],spec()))
        bb=F.scaled_dot_product_attention(b,b,b,is_causal=True)
        self.assertFalse(torch.allclose(aa[:,:,7:],bb[:,:,13:]))

    def test_assignment_and_total(self):
        z=torch.tensor([[1.,0.],[0.,1.],[1.,0.],[2.,0.],[-1.,-1.]])
        select=torch.tensor([0,1])
        weights=multiplicity(z,select)
        torch.testing.assert_close(weights,torch.tensor([1.5,.5]))
        r=SimpleNamespace(z=z)
        q=dict(z=z[select],idx=select,meta=dict(name='wide',selected_wide=[.1,.2]),sources=[[0],[1]])
        bias,_,scope=intervention(r,[None,q],'cluster4')
        torch.testing.assert_close(bias.exp(),torch.tensor([6.,2.]))
        self.assertEqual(scope,'all')
        self.assertIsNone(intervention(r,[None,q],'repeat4'))
        repeat_layout([None,q])
        self.assertEqual(q['meta']['k'],8)
        self.assertEqual(q['idx'].tolist(),[0]*4+[1]*4)
        self.assertEqual(q['sources'],[[0]]*4+[[1]]*4)
        self.assertTrue(torch.equal(q['z'],z[select].repeat_interleave(4,0)))
        with self.assertRaises(AssertionError):
            intervention(r,[None,q],'unknown')
        with self.assertRaises(AssertionError):
            intervention(r,[None,None,q],'zero')


if __name__=='__main__':
    unittest.main()
