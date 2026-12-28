import json
import tempfile
import os
import unittest
from pathlib import Path

import torch

from lt import signal_split as n
from lt.host import Adapter
from lt.learn import inputs, frozen_init
from lt.evidence import Comparison
from lt.routes import Routes
from lt.locks import digest


def spec(mode):
    return dict(split_signal=n.config(mode),readout=n.quad.config(n.FEATURE),feature=n.FEATURE,
                slots=[0],ref_k=[16],taps=[16],side=448,k=64,arch="m512",init="fixture",
                routes=["wide"],require_cache=True,deterministic=True,action="eval")


class Split(unittest.TestCase):
    def test_identical_capacity(self):
        out=[]
        for mode in n.MODES:
            torch.manual_seed(155)
            m=Comparison(Adapter("m512"),n.FEATURE)
            n.configure(m,spec(mode))
            self.assertIn(mode,m.name)
            out.append(sum(p.numel() for p in m.parameters() if p.requires_grad))
            with self.assertRaisesRegex(ValueError,"wrong N3"):
                n.configure(m,spec(mode))
        self.assertEqual(len(set(out)),1)

    def test_project_then_center(self):
        m=Comparison(Adapter("m512"),n.FEATURE)
        n.configure(m,spec("peak_center"))
        torch.nn.init.normal_(m.content_up.weight)
        for k in (16,64):
            x=torch.randn(k,64)
            centered=m.content_up(x)
            plain=x @ m.content_up.weight.T
            self.assertTrue(torch.equal(centered,plain-plain.mean(0,keepdim=True)))
            self.assertLess(float(centered.mean(0).abs().max()),3e-6)
            centered.square().mean().backward()
            self.assertTrue(m.content_up.weight.grad.norm()>0)
        with self.assertRaises(ValueError):
            m.content_up(torch.randn(2,16,64))

    def test_image(self):
        x=torch.randn(64,13)
        x[:,8]=1.
        for m in n.MODES:
            image,direction=m.split("_")
            e=n.exposure(x,image,direction,.6875)
            if image=="map": self.assertTrue(torch.equal(e,x))
            elif image=="constant": self.assertFalse(torch.count_nonzero(e[:,:8]))
            elif image=="level": self.assertTrue(torch.equal(e[:,:8],x[:,:8].mean(0).expand_as(e[:,:8])))
            else: self.assertTrue((e[:,:8]==.375).all())
            if direction=="off": self.assertFalse(torch.count_nonzero(e[:,8:]))
            else: self.assertTrue(torch.equal(e[:,8:],x[:,8:]))
        x[1,8]=0.
        with self.assertRaises(ValueError): n.exposure(x,"peak","center",.45)

    def test_no_unlocked_controls(self):
        c=spec("peak_center")
        n.validate(c)
        for diff in (dict(w2=True),dict(k=32),dict(feature="map"),dict(n3_control="moved"),
                     dict(split_signal={**c["split_signal"],"head_sha256":"changed"})):
            with self.assertRaises(ValueError): n.validate(dict(c,**diff))

    @unittest.skipUnless(os.getenv("N3_CACHE_TEST"),"local route readouts and tune")
    def test_tune_and_state(self):
        from lt.spatial_readout import _panel
        from lt.routes_map_extract import load
        from lt.records import labels, read
        cfg=read(labels("W2-64-unit")[0]/"config.json")
        host=type("H",(),dict(device="cpu"))()
        def pair(r):
            return Routes(load(r["view_id"],r["image_sha256"])[0],
                          [load(r["support_view_ids"][0],r["support_sha256s"][0])[0]])
        pairs=[pair(r) for r in _panel(["tune"])[:4]]
        for mode in n.MODES:
            c=dict(cfg)
            c.pop("w2")
            c["split_signal"]=n.config(mode)
            m=frozen_init(c,host)
            for q in pairs:
                base=inputs(q,"wide",64,c,m)[-1]
                self.assertTrue(torch.equal(m.base(base["z"]),m(base["z"],base["extra"])))
                x=base["extra"]
                if mode.startswith("peak_"):
                    score,prob=n.vis.readout(q,n.head("peak"))
                    self.assertAlmostEqual(float(x[0,0]),2*prob-1,places=6)
                if mode=="map_center":
                    self.assertTrue(torch.equal(x,inputs(q,"wide",64,cfg,m)[-1]["extra"]))
            loss=m(base["z"],x).float().square().mean()
            loss.backward()
            self.assertTrue(m.up.weight.grad.norm()>0)
            with torch.no_grad():
                m.up.weight.normal_(0,.01)
                m.content_up.weight.normal_(0,.01)
                expected=m(base["z"],x)
            with tempfile.TemporaryDirectory() as root:
                snap=Path(root)/"test.pt"
                torch.save(dict(arch=m.name,weights=m.state_dict()),snap)
                dev=dict(c,action="eval",init=str(snap),init_sha256=digest(snap))
                restored=frozen_init(dev,host)
                self.assertTrue(torch.equal(expected,restored(base["z"],x)))
