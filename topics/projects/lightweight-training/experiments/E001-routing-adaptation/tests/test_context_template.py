import unittest
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from lt import context_template as z7
from lt.context_transfer import edit as transfer
from lt.routes import Routes
from lt.learn import inputs


def fixture():
    gen=torch.Generator().manual_seed(71)
    def image():
        return dict(hw=(16,16),z=torch.randn(256,64,generator=gen).bfloat16(),
                    h16=torch.randn(256,4,32,generator=gen).bfloat16())
    r=Routes(image(),[image()])
    r.aux=image()["z"]
    r.template=(F.normalize(r.refs[0]["z"].double(),dim=-1)-F.normalize(r.aux.double(),dim=-1)).float()
    r.template_sha256="0"*64
    return r


def cfg():
    return dict(action="eval",side=448,taps=[16],k=64,ref_k=[16],slots=[0],
                require_cache=True,arch="m512",start=0,stop=None,stride=1,panels=["dev1","dev2"],
                routes=list(z7.NAMES),context_template=z7.VERSION,adapter="z7_e1_map",feature="map",
                micro_eval=4,fields=["vis","type","loc","binding"])


class Template(unittest.TestCase):
    def test_z6_equivalence(self):
        r=fixture()
        for m in z7.MODES:
            org=transfer(r.z,r.refs[0]["z"],r.aux,m)
            x=z7.edit(r.z,r.template,m)
            self.assertLessEqual((org!=x).sum().item(),2)
            self.assertLess((org.float()-x.float()).abs().max().item(),.017)

    def test_dose_and_zeros(self):
        r=fixture()
        tiny=r.template*.14
        x=z7.edit(r.z,tiny,"aligned")
        cos=lambda a:F.cosine_similarity(a.double(),r.z.double())
        for m in z7.MODES:
            self.assertTrue(torch.equal(z7.edit(r.z,torch.zeros_like(tiny),m),r.z))
            if m=="identity":
                continue
            y=z7.edit(r.z,tiny,m)
            self.assertLess((cos(x)-cos(y)).abs().max().item(),.001)
            self.assertLess((y.double().norm(dim=1)/r.z.double().norm(dim=1)-1).abs().max().item(),.002)

    def test_template_source(self):
        h=z7.TemplateHost.__new__(z7.TemplateHost)
        z7.TileHost.__init__(h,SimpleNamespace(side=448,n=256,taps=[16]),"TW")
        h.identifiers={"p":"hash"}
        s="0"*64
        row=dict(supports=["normal#"+s],support_view_ids=["p/OK/n"],support_sha256s=[s],
                 image="query#"+s,view_id="p/q",image_sha256=s,category="p")
        self.assertEqual(h.trace(row)["digest"],"hash")
        with self.assertRaises(ValueError):
            h.trace(dict(row,category="q"))

    def test_slots_and_collisions(self):
        r=fixture()
        c=cfg()
        ref=inputs(r,"wide",64,dict(ref_k=[16],feature="map"))
        for name in c["routes"]:
            out=inputs(r,name,64,c)
            for k in ("z","idx"):
                self.assertTrue(torch.equal(out[0][k],ref[0][k]))
            for k in ("idx","extra"):
                self.assertTrue(torch.equal(out[1][k],ref[1][k]))
        for change in [dict(context_transfer="reference-context-v1"),dict(action="prepare"),
                       dict(vision_position="identity"),dict(arch="t320")]:
            with self.assertRaises(ValueError):
                z7.validate(dict(c,**change))
