"""Z11 deployment path tests, no task predictions."""
import json
import os
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

import torch
from torch.nn import functional as F

from lt import residual_deploy as z
from lt.locks import ROOT


def configs():
    spec=json.loads((Path(os.environ["LT_EXP"])/"configs/z11.json").read_text())
    return [dict(**spec["common"],**j,seed=42,side=448,taps=[16],slots=[0],ref_k=[16],
                 start=0,stop=None,stride=1,fields=["vis","type","loc","binding"])
            for j in spec["jobs"]]


class Residual(unittest.TestCase):
    def test_config(self):
        cs=configs()
        for c in cs:
            z.validate(c)
        self.assertEqual(len(cs),8)
        for k,v in (("k",16),("context_transfer","old"),("micro_eval",1),("residual_summary","bad"),
                    ("routes",["z11_fixed"]),("panels",["tune"]),("adapter","z7_m512")):
            with self.assertRaises(ValueError):
                z.validate({**cs[0],k:v})

    def test_angles(self):
        g=torch.Generator().manual_seed(88)
        q=torch.randn(256,22,generator=g).bfloat16()
        base=torch.randn(256,22,generator=g)*.05
        v=torch.randn(256,22,generator=g)*.12
        aligned=z.template.edit(q,base,"aligned")
        c=lambda y:F.cosine_similarity(q.float(),y.float(),dim=1)
        for center,mode in [(False,"aligned"),(True,"spatial")]:
            start=z.prescribed(q,base,v*0,center)
            self.assertTrue(torch.equal(start,z.template.edit(q,base,mode)))
            y=z.prescribed(q,base,v,center)
            self.assertFalse(torch.equal(start,y))
            self.assertLess((c(y)-c(aligned)).abs().max(),.002)

    def test_no_mutation(self):
        a=[dict(alpha=torch.tensor(3.),left=torch.ones(2)) for _ in range(3)]
        state=z.only_ridge(dict(layers=a))
        self.assertTrue(all(s["alpha"]==0 for s in state["layers"]))
        self.assertTrue(all(s["alpha"]==3 for s in a))
        self.assertIs(a[0]["left"],state["layers"][0]["left"])

    @unittest.skipUnless(os.environ.get("Z11_TUNE")=="1","cached training example")
    def test_route(self):
        from lt.data import load_rows
        from lt.learn import inputs
        from lt.host import make_slots
        from lt.evidence import add_evidence
        from lt.locks import digest
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"],"")
        path=ROOT/"manifests/tune.jsonl"
        self.assertEqual(digest(path),"05c72685647a7a05b99b97b0e51de083bfb8ef204669fca346fa280e1f5b447d")
        row=load_rows(path)[0]
        self.assertEqual((row["role"],row["support_role"]),("train","train"))
        # Z7 cached both layouts only for training supports. Use one of
        # these as the synthetic tiled query, never a development image.
        row=dict(row,image=row["supports"][0],view_id=row["support_view_ids"][0],
                 image_sha256=row["support_sha256s"][0])
        host=NS(side=448,n=256,device="cpu",cache_dir=ROOT/"cache/vision-448",
                taps=(16,),hits=0,writes=0)
        cs=configs()
        proxy=z.ResidualHost(host,cs[0])
        r=proxy.images(row)
        raw=z.Routes(r.q,r.refs)
        before=r.z.clone()
        self.assertEqual(proxy.trace(row)["state"],r.sha)
        self.assertEqual(len(proxy.states),24)
        for c in cs[4:]:
            r.allowed=tuple(c["routes"])
            for name in r.allowed:
                slot=inputs(r,name,64,c)[1]
                base=make_slots(raw,"wide",64,[16])[1]
                add_evidence(raw,base,"map")
                self.assertTrue(torch.equal(slot["idx"],base["idx"]))
                self.assertTrue(torch.equal(slot["extra"],base["extra"]))
                if name in ("z11_legacy","z11_spatial","z11_tile"):
                    mode=dict(z11_legacy="aligned",z11_spatial="spatial",z11_tile="identity")[name]
                    expected=z.template.edit(raw.z,r.template,mode)[base["idx"]]
                    self.assertTrue(torch.equal(slot["z"],expected))
                self.assertEqual(slot["meta"]["context_residual"]["state_sha256"],r.sha)
        self.assertTrue(torch.equal(r.z,before))
        self.assertEqual((proxy.writes,proxy.hits,proxy.tile_calls),(0,2,0))
