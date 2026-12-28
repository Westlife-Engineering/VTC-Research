"""Z8. Numeric and input-path checks."""
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch
from torch.nn import functional as F

from lt import coordinate_cue as z8
from lt.host import tensor_hash
from lt.learn import inputs


class Cue(unittest.TestCase):
    def test_axis_and_diagonal(self):
        for j in range(4):
            v=z8.offset(z8.w1.normalized([int(i==j) for i in range(4)]),"cpu")
            self.assertEqual((v>0).tolist(),[bool(j%2),bool(j//2)])
            self.assertLess(v.norm().item(),.708)
        self.assertEqual(float(z8.offset([1,-1,-1,1],"cpu").norm()),0.)
        self.assertTrue(torch.equal(z8.offset([0]*4,"cpu"),torch.zeros(2,dtype=torch.float64)))
        with self.assertRaises(ValueError):
            z8.offset([1,1,1,1],"cpu")

    def test_grid(self):
        g=torch.Generator().manual_seed(9821)
        x=lambda *dims:torch.randn(*dims,generator=g,dtype=torch.float64)
        w=x(256,2)
        dual=w@torch.linalg.inv(w.T@w)
        s,r=x(256,2)*.01,x(256,2)
        u=F.normalize(x(16,256),dim=-1)
        indices=torch.arange(16)*16
        xy=z8.offset([-1,1,-1,1],"cpu").expand(len(u),-1)
        v,_=z8.z4.change(u,xy,"kernel",w,dual,s,r)
        t=z8.grid_direction(u,indices,v,w,dual,s)
        torch.testing.assert_close((t-u).norm(dim=1),(v-u).norm(dim=1),rtol=0,atol=1e-10)
        torch.testing.assert_close(t@w,u@w,rtol=0,atol=1e-10)
        self.assertFalse(torch.allclose(v,t))

    @unittest.skipUnless(os.environ.get("LT_TEST_Z8")=="1","real 448 caches")
    def test_deployment(self):
        from lt.records import ROOT
        from lt.tile_views import TileHost
        from lt.data import load_rows
        spec=json.loads((Path(__file__).resolve().parents[1]/"configs/z8.json").read_bytes())
        host=SimpleNamespace(n=256,side=448,taps=(16,),cache_dir=ROOT/"cache/vision-448",
                             device=torch.device("cpu"),hits=0,writes=0)
        rows=load_rows(ROOT/"manifests/dev1.jsonl")[::24]+load_rows(ROOT/"manifests/dev2.jsonl")[::24]
        proxy=TileHost(host,"WW")
        safety=[]
        for row in rows:
            routes=proxy.images(row,must_hit=True)
            record={}
            for j in spec["jobs"]:
                k=j["k"]
                c=dict(**spec["common"],**j,side=448,taps=[16],ref_k=[16],slots=[0],
                       start=0,stop=None,stride=1,fields=["vis","type","loc","binding"],init_sha256=z8.A2)
                baseline=inputs(routes,"wide",k,dict(ref_k=[16]))
                for name in c["routes"]:
                    slots=inputs(routes,name,k,c)
                    self.assertTrue(torch.equal(slots[0]["z"],baseline[0]["z"]))
                    q=slots[1]
                    self.assertNotIn("extra",q)
                    self.assertTrue(torch.equal(q["idx"],baseline[1]["idx"]))
                    a=q["meta"]["coordinate_cue"]
                    self.assertEqual(a["original"],tensor_hash(baseline[1]["z"]))
                    self.assertEqual(tensor_hash(q["z"])==a["original"],name=="cue_identity")
                    m=torch.tensor(a["measurements"])
                    record[k,a["mode"]]=m[:,6]
                    safety.append((a["max_error"],float(m[:,-1].abs().max()),float((m[:,6]-m[:,7]).abs().max())))
            for k in (16,64):
                for a in ("read","both","reverse","random","grid"):
                    b="matched" if a=="read" else "kernel"
                    torch.testing.assert_close(record[k,a],record[k,b],rtol=0,atol=1e-7)
        values=torch.tensor(safety).max(0).values
        self.assertLess(float(values.max()),.01)
        self.assertEqual((host.hits,host.writes),(32,0))
        print("Z8 preflight",len(safety),"max readout, norm, dose error",values.tolist())
