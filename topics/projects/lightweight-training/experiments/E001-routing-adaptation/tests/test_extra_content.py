"""K7 counterfactual source accounting and frozen image path."""
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch

from lt import extra_content as ec
from lt.host import make_slots, tensor_hash
from lt.learn import inputs


class ExtraContent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec=json.loads((Path(__file__).resolve().parents[1]/"configs/k7.json").read_bytes())
        cls.configs=[dict(**spec["common"],**j,side=448,taps=[16],ref_k=[16],slots=[0],
                          start=0,stop=None,stride=1,fields=["vis","type","loc","binding"])
                     for j in spec["jobs"]]

    def test_reject_drift(self):
        for c in self.configs:
            self.assertEqual(ec.parent_config(c)["adapter"],"k4_"+c["content_weight"])
            for drift in (dict(stop=8),dict(k=16),dict(routes=c["routes"][::-1]),dict(order="switch"),
                          dict(content_weight="div"),dict(arch="t320"),dict(extra_content="shuffle")):
                with self.assertRaises(ValueError):
                    ec.parent_config(dict(c,**drift))

    def test_marginal(self):
        idx=torch.arange(64)*4
        x=torch.arange(256,dtype=torch.bfloat16)[:,None].expand(-1,3584).contiguous()
        normal=-x-1
        q=dict(idx=idx,z=x[idx],sources=[[i] for i in idx.tolist()],meta=dict(name="wide"))
        center=idx[::4]
        core=dict(idx=center,z=x[center])
        moved=~torch.isin(idx,center)
        for m in ec.MODES:
            a=ec.replace(q,core,normal,m)
            self.assertTrue(torch.equal(a["idx"],idx))
            self.assertTrue(torch.equal(a["z"][~moved],x[center]))
            self.assertTrue(torch.all(a["z"][moved,0]!=x[idx[moved],0]))
            info=a["meta"]["extra_content"]
            if m=="normal":
                self.assertTrue(torch.equal(a["z"][moved],normal[idx[moved]]))
            else:
                self.assertEqual(sorted(info["donor_idx"]),idx[moved].tolist())
                self.assertTrue(torch.equal(a["z"][moved],x[info["donor_idx"]]))
            self.assertTrue(torch.equal(q["z"],x[idx]))
        with self.assertRaises(ValueError):
            ec.replace(q,dict(core,z=-x[center]),normal,"normal")

    @unittest.skipUnless(os.environ.get("K7_CACHE")=="1","frozen cache")
    def test_real_path(self):
        from lt.data import load_rows
        from lt.locks import ROOT
        from lt.tile_views import TileHost
        host=SimpleNamespace(n=256,side=448,taps=(16,),cache_dir=ROOT/"cache/vision-448",
                             device=torch.device("cpu"),hits=0,writes=0)
        proxy=TileHost(host,"WW")
        count=0
        for row in load_rows(ROOT/"manifests/route.jsonl")[::96]:
            routes=proxy.images(row,must_hit=True)
            grouped={}
            for c in self.configs:
                route,mode=c["key_depth"],c["extra_content"]
                ref,orig=make_slots(routes,route,64,[16])
                core=routes.route(route,16)
                s,q=inputs(routes,route,64,c)
                self.assertTrue(torch.equal(ref["z"],s["z"]))
                self.assertTrue(torch.equal(orig["idx"],q["idx"]))
                info=q["meta"]["extra_content"]
                self.assertEqual(info["original"],tensor_hash(orig["z"]))
                mask=~torch.isin(q["idx"],core["idx"])
                self.assertTrue(torch.equal(q["z"][~mask],core["z"]))
                donor=routes.z if mode=="permute" else routes.refs[0]["z"]
                self.assertTrue(torch.equal(q["z"][mask],donor[info["donor_idx"]]))
                h=tensor_hash(q["z"])
                self.assertEqual(h,grouped.setdefault((route,mode),h))
                self.assertNotEqual(h,info["original"])
                count+=1
        self.assertEqual((host.writes,count),(0,64))
