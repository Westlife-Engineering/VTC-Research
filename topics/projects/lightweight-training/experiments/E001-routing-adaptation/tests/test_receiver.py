import json
from pathlib import Path
import random
from types import SimpleNamespace
import unittest

import torch
from torch import nn

from lt.receiver import Receiver, SIZE, WARM, cosine_lr, kl, select, view
from lt.receiver_worker import build, check


def layers(count):
    def linear(m):
        return nn.Linear(32,m).eval().requires_grad_(False)
    return SimpleNamespace(layers=[SimpleNamespace(self_attn=SimpleNamespace(
        q_proj=linear(32), v_proj=linear(8))) for i in range(count)])


class ReceiverTest(unittest.TestCase):
    def test_simulator(self):
        state = random.getstate()
        a = [view(i,768) for i in range(768)]
        self.assertEqual(state,random.getstate())
        self.assertEqual([sum(v["route"]==k for v in a) for k in ("grid","random","fps","full")],
                         [390,154,114,110])
        self.assertEqual(min(v["k"] for v in a),29)
        self.assertTrue(all(.09999<=z["floor"]<=z["ratio"]<=1. for z in a))
        self.assertEqual(a,[view(i,768) for i in range(768)])
        self.assertEqual(len(set(z["draw_seed"] for z in a)),len(a))

    def test_grid(self):
        z=torch.randn(256,8)
        for k in (16,29,33,64,98,225,242,256):
            s=select(z,dict(k=k,route="grid",draw_seed="0c"))
            n=next(n for n in range(1,17) if n*n>=k)
            w=16//n
            cells=[(i//16//w)*n+(i%16//w) for i in s]
            self.assertEqual(sorted(cells),list(range(k)))
            self.assertTrue(all(i//16<n*w and i%16<n*w for i in s))

    def test_farthest(self):
        z=torch.arange(256.)[:,None]
        v=dict(route="fps",k=1,draw_seed="2a")
        first,=select(z,v)
        seq=[first]
        for _ in range(31):
            d= (z-z[seq].T).square().min(1).values
            seq.append(int(d.argmax()))
        self.assertEqual(select(z,dict(v,k=32)),sorted(seq))
        self.assertEqual(select(z*0,dict(v,k=256)),list(range(256)))
        for mode in ("random","fps","grid"):
            item=dict(v,route=mode,k=33)
            out=select(z,item)
            self.assertEqual(out,select(z,item))
            self.assertEqual(len(set(out)),33)

    def test_capacity(self):
        for arch,count in SIZE.items():
            m=build(arch,"cpu")
            self.assertEqual(sum(p.numel() for p in m.parameters()),count)

    def test_bind(self):
        x=torch.randn(7,32)
        m=Receiver("qv12v11",layers=2,width=32,value_width=8).eval()
        host=layers(2)
        projs=[p for l in host.layers for p in (l.self_attn.q_proj,l.self_attn.v_proj)]
        def both():
            return torch.cat([p(x) for p in projs],-1)
        y=both()
        with m.bind(host):
            with m.enable():
                u=both()
                self.assertTrue(torch.equal(y,u))
                self.assertIs(m(x),x)
                self.assertEqual(m.calls,4)
                u.square().sum().backward()
                for p in m.branches:
                    for b in p:
                        self.assertGreater(float(b.up.weight.grad.norm()),0.)
                        self.assertEqual(float(b.down.weight.grad.norm()),0.)
                torch.optim.SGD(m.parameters(),.01).step()
                self.assertFalse(torch.equal(y,both()))
            self.assertTrue(torch.equal(y,both()))
            self.assertTrue(all(p.grad is None for a in projs for p in a.parameters()))
        self.assertTrue(all(not a._forward_hooks for a in projs))
        self.assertTrue(torch.equal(y,both()))

    def test_cleanup(self):
        host=layers(2)
        first=host.layers[0].self_attn.q_proj
        host.layers[1].self_attn.v_proj=nn.Linear(32,1).eval().requires_grad_(False)
        m=Receiver("qv16",layers=2,width=32,value_width=8)
        with self.assertRaises(AssertionError),m.bind(host):
            self.fail()
        self.assertFalse(first._forward_hooks)
        self.assertFalse(m.installed)

    def test_forward_kl(self):
        y=torch.randn(3,2503)
        x=torch.randn_like(y,requires_grad=True)
        val=kl(x,y)
        val.mean().backward()
        torch.testing.assert_close(x.grad,(x.detach().softmax(-1)-y.softmax(-1))/3)
        self.assertTrue((val>0).all())
        self.assertTrue(torch.equal(kl(y,y),torch.zeros(3)))
        with self.assertRaises(ValueError):
            kl(y,x)

    def test_schedule(self):
        lr=[cosine_lr(i,96) for i in range(97)]
        self.assertEqual(lr[:3],[1/3,2/3,1.])
        self.assertTrue(all(a>b>=0 for a,b in zip(lr[3:-1],lr[4:])))
        self.assertEqual(lr[-1],0.)

    def test_smoke_protocol(self):
        s=json.loads((Path(__file__).resolve().parents[1]/"configs/i1-smoke.json").read_bytes())
        for j in s["jobs"]:
            c=dict(s["common"],**j,seed=42,start=0,stride=1,slots=[0],ref_k=[16],side=448,
                   taps=[16],manifests={"warm":WARM})
            check(c)
            for key,value in (("panels",["dev1"]),("stop",None),("k",64),("ref_k",[256]),
                              ("objective","ce"),("arch","qv11"),("lr",1e-3)):
                with self.assertRaises(AssertionError):
                    check(dict(c,**{key:value}))
