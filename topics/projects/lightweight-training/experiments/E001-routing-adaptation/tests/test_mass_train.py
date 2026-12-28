import unittest
from types import SimpleNamespace

import torch

from lt.host import Host
from lt.learn import stream
from lt.mass import intervention
from lt.routes import Routes


class Toy:
    def __call__(self, inputs_embeds, position_ids, use_cache, return_dict, attention_mask):
        assert not attention_mask.requires_grad and not use_cache
        assert float(attention_mask[0,0,0,1]) < -1e5
        return SimpleNamespace(last_hidden_state=attention_mask[:,0].softmax(-1) @ inputs_embeds)


class MassTrain(unittest.TestCase):
    def test_bias_frozen(self):
        fake=SimpleNamespace(model=SimpleNamespace(lm_head=torch.nn.Identity()),lm=Toy())
        pair=Routes(dict(hw=(4,4),z=torch.zeros(16,4)),[])
        pair.wide=[i/16 for i in range(16)]
        slots=[{},dict(z=torch.zeros(4,8),idx=torch.tensor([0,1,3,15]),meta=dict(name='wide'))]
        for t in ('zero','focus1','roll1','reverse1'):
            b=intervention(pair,slots,t)
            z=torch.randn(13,8,requires_grad=True)
            x=(z,torch.zeros(3,13,dtype=torch.long),[0,1],[(1,3),(5,9)])
            Host.logits(fake,[x],mass=b).sum().backward()
            self.assertTrue(torch.isfinite(z.grad).all())
            self.assertTrue((z.grad>0).all())
            w=z.grad[5:9,0]
            torch.testing.assert_close(w/w.mean(), b[0].exp())
        with self.assertRaises(AssertionError):
            Host.logits(fake,[x],mass=(b[0].requires_grad_(True),b[1],b[2]))

    def test_objective_lock(self):
        c=dict(routes=['wide'],k=64,action='train',fields=['vis'],slots=[0])
        row=dict(view_id='q',support_view_ids=['a'],questions={'vis':dict(question_id='x')})
        base=stream([row],c)
        self.assertNotIn('train_mass',base[0])
        changed=stream([row],dict(c,train_mass='zero'))
        self.assertEqual(changed,[dict(base[0],train_mass='zero')])
        with self.assertRaises(AssertionError):
            stream([row],dict(c,train_mass='repeat4'))
