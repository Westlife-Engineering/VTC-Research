import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch

from lt.host import Adapter
from lt.learn import frozen_init, inputs, model_hash, stream
from lt.locks import digest
from lt.routes import Routes


def sample():
    return dict(hw=(16,16), z=torch.randn(256,3584).bfloat16(),h16=torch.randn(256,4,32).bfloat16())


class Binding(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        torch.manual_seed(103)
        self.p=Routes(sample(),[sample()])
        self.h=SimpleNamespace(device='cpu')
        self.path=Path(self.tmp.name)
        self.temp=self.path/'temperature.json'
        self.temp.write_text(json.dumps(dict(values={l:{str(k):dict(T=.21) for k in (16,64)}
                                                      for l in ('merge_anchor','reserve_mean')})))
        self.base=Adapter('m512')
        torch.nn.init.normal_(self.base.up.weight,std=.005)
        self.start=self.path/'start.pt'
        self.dump(self.base,self.start)

    @staticmethod
    def dump(m,path):
        torch.save(dict(arch=m.name,weights=m.state_dict()),path)

    def cfg(self,mode,k,l='merge_anchor'):
        return dict(action='train',pool=mode,arch='m512',init=str(self.start),init_sha256=digest(self.start),
                    ref_k=[16],slots=[0],temperature=.21,temperature_file=str(self.temp),fields=['vis'],
                    temperature_sha256=digest(self.temp),routes=[l],k=k)

    def test_gradient_and_reload(self):
        for mode in ('learn','post'):
            for k in (16,64):
                for l in ('merge_anchor','reserve_mean'):
                    c=self.cfg(mode,k,l)
                    net=frozen_init(c,self.h)
                    self.assertEqual(sum(p.numel() for p in net.parameters() if p.requires_grad),3584)
                    opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=.01, weight_decay=0)
                    self.assertEqual(model_hash(self.base),model_hash(net.base))
                    slot=inputs(self.p,l,k,c,net)[-1]
                    raw=self.p.route(l,k)
                    self.assertEqual(raw['sources'],slot['sources'])
                    self.assertTrue(torch.equal(raw['z'],slot['z']))
                    out=net(slot['z'])
                    self.assertTrue(torch.equal(out,self.base(raw['z'])))
                    (out.float()*torch.randn_like(out.float())).mean().backward()
                    self.assertGreater(net.projection_gradients()[0],0.)
                    self.assertTrue(all(p.grad is None for p in net.base.parameters()))
                    opt.step()
                    y=self.path/'updated.pt'
                    self.dump(net,y)
                    ev=dict(c,action='eval',init=str(y),init_sha256=digest(y))
                    restored=frozen_init(ev,self.h)
                    with torch.no_grad():
                        a=inputs(self.p,l,k,ev,restored)[-1]
                        b=inputs(self.p,l,k,ev,net)[-1]
                        self.assertFalse(torch.equal(raw['z'],a['z']))
                        self.assertTrue(torch.equal(a['z'],b['z']))
                        self.assertTrue(torch.equal(restored(a['z']),net(b['z'])))
                        self.assertEqual(len(a['meta']['source_weights']),k)
                    self.assertEqual(model_hash(self.base),model_hash(net.base))

    def test_controls_and_stream(self):
        for m in ('mean','fixed'):
            c=self.cfg(m,16)
            with self.assertRaises(ValueError):
                frozen_init(c,self.h)
            c['action']='eval'
            net=frozen_init(c,self.h)
            self.assertFalse(any(p.requires_grad for p in net.parameters()))
            row=dict(view_id='q',support_view_ids=['r'],questions={'vis':dict(question_id='v')})
            self.assertEqual(stream([row],c)[0]['temperature_sha256'],digest(self.temp))
            self.assertEqual(stream([row],c)[0]['pool'],m)
        with self.assertRaises(ValueError):
            frozen_init(dict(c,temperature=.28),self.h)
        with self.assertRaises(ValueError):
            frozen_init(dict(c,temperature_sha256='x'),self.h)
        with self.assertRaises(ValueError):
            inputs(self.p,'merge_anchor',16,c)
