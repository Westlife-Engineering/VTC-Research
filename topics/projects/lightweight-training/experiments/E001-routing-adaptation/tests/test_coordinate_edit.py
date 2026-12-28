import json
from pathlib import Path
import os
from types import SimpleNamespace
import unittest

import torch

from lt import coordinate_edit as ce
from lt.host import tensor_hash
from lt.learn import inputs


class TestEdit(unittest.TestCase):
    def test_opposite(self):
        a=torch.tensor([[.2,-.5],[-.8,.25]])
        b=torch.tensor([[-.55,.6],[.1,.7]])
        c=ce.displacements(a,b)
        self.assertTrue(torch.equal(c["fold"],-c["restore"]))
        self.assertTrue(torch.equal(c["horizontal"]+c["vertical"],-2*a))

    def test_geometry(self):
        g=torch.Generator().manual_seed(421)
        def x(n,d):
            return torch.randn((n,d),generator=g,dtype=torch.float64)
        w,s,r=x(32,2),x(32,2)/120,x(32,2)
        dual=w@torch.linalg.inv(w.T@w)
        y=x(96,32)
        u=y/ce.norm(y)
        displacement=x(96,2)
        angles={}
        for mode in ce.MODES:
            z,d=ce.change(u,displacement,mode,w,dual,s,r)
            torch.testing.assert_close(ce.norm(z),ce.norm(u),rtol=0,atol=2e-13)
            target=displacement@s.T@w if mode in ("read","both") else torch.zeros_like(d)
            torch.testing.assert_close(z@w-u@w,target,rtol=0,atol=5e-13)
            angles[mode]=ce.norm(z-u)
        for p,q in (("read","matched"),("both","kernel"),("both","random")):
            torch.testing.assert_close(angles[p],angles[q],rtol=0,atol=1e-11)
        self.assertTrue((angles["both"]>=angles["read"]).all())
        with self.assertRaises(ValueError):
            ce.change(u,displacement,"unknown",w,dual,s,r)
        with self.assertRaises(ValueError):
            ce.change(u,displacement*1e4,"both",w,dual,s,r)

    @unittest.skipUnless(os.environ.get("Z4_REPLAY")=="1","Z2 cache with coordinate heads")
    def test_images(self):
        from lt.records import ROOT
        from lt.tile_views import TileHost
        from lt.data import load_rows
        spec=json.loads((Path(__file__).resolve().parents[1]/"configs/z4.json").read_bytes())
        host=SimpleNamespace(n=256,side=448,taps=(16,),cache_dir=ROOT/"cache/vision-448",
                             device=torch.device("cpu"),hits=0,writes=0)
        rows=load_rows(ROOT/"manifests/dev1.jsonl")[::24]+load_rows(ROOT/"manifests/dev2.jsonl")[::24]
        safety=[]
        for tag in ce.TARGETS:
            proxy=TileHost(host,tag)
            for row in rows:
                routes=proxy.images(row,must_hit=True)
                locked={}
                for job in spec["jobs"]:
                    if job["tile_views"]!=tag:continue
                    c=dict(**spec["common"],**job,side=448,taps=[16],ref_k=[16],slots=[0],
                           start=0,stop=None,stride=1,fields=["vis","type","loc","binding"])
                    base=inputs(routes,"wide",64,dict(ref_k=[16],feature=c.get('feature')))
                    for name in job["routes"]:
                        slots=inputs(routes,name,64,c)
                        self.assertTrue(torch.equal(slots[0]["z"],base[0]["z"]))
                        a,b=slots[-1],base[-1]
                        self.assertTrue(torch.equal(a["idx"],b["idx"]))
                        if c.get("feature"):self.assertTrue(torch.equal(a["extra"],b["extra"]))
                        meta=a["meta"]["coordinate_edit"]
                        self.assertEqual(meta["original"],tensor_hash(b["z"]))
                        sha=tensor_hash(a["z"])
                        self.assertEqual(sha,locked.setdefault(name,sha))
                        if name=="pos_original": self.assertEqual(sha,meta["original"])
                        else: self.assertNotEqual(sha,meta["original"])
                        m=torch.tensor(meta["measurements"])
                        self.assertEqual(tuple(m.shape),(64,9))
                        safety.append((meta["max_error"],m[:,8].abs().max().item(),
                                       (m[:,6]-m[:,7]).abs().max().item()))
                self.assertEqual(set(ce.names(tag)),set(locked))
        a=torch.tensor(safety).max(0).values
        print("BF16 replay",len(rows),"views",len(safety),"layouts. Max score/norm/dose errors",a.tolist())
        self.assertTrue(bool((a<torch.tensor([.05,.01,.01])).all()))
        self.assertEqual((host.hits,host.writes),(64,0))

