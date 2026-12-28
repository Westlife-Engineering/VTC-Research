import gzip
import json
import os
from types import SimpleNamespace
import unittest
import torch

from lt.host import slot_info
from lt.learn import inputs
from lt.routes import Routes
from lt.tile_factor import TileFactorHost, VERSION, NAMES, validate


def fixture():
    g=torch.Generator().manual_seed(122)
    def image():
        return dict(hw=(16,16),z=torch.randn(256,32,generator=g).bfloat16(),
                    h16=torch.randn(256,4,48,generator=g).bfloat16())
    q=Routes(image(),[image()])
    q.tiled=Routes(image(),q.refs)
    return q


def spec(use_map):
    return dict(action="eval",side=448,taps=[16],k=64,ref_k=[16],slots=[0],
                require_cache=True,arch="m512",start=0,stop=None,stride=1,panels=["dev1","dev2"],
                routes=list(NAMES if use_map else NAMES[::2]),tile_factor=VERSION,
                adapter="z3_"+("e1_map" if use_map else "m512"),feature="map" if use_map else None,
                micro_eval=4,fields=["vis","type","loc","binding"])


class TileFactor(unittest.TestCase):
    def test_all_routes(self):
        q=fixture()
        src=[q,q.tiled]
        for m in [False,True]:
            c=spec(m)
            refs=[inputs(x,"wide",64,dict(ref_k=[16],feature=c["feature"])) for x in src]
            for name in c["routes"]:
                i,j,l=map(int,name[-3:])
                s=inputs(q,name,64,c)
                self.assertEqual(slot_info(s[:1]),slot_info(refs[0][:1]))
                a=s[1]
                self.assertTrue(torch.equal(a["idx"],refs[i][1]["idx"]))
                self.assertTrue(torch.equal(a["z"],src[j].z[a["idx"]]))
                if m:
                    w=torch.tensor(src[l].wide)
                    med=w.median()
                    scale=(w-med).abs().median().clamp_min(1e-4)*1.4826
                    v=w[a["idx"]]
                    r=((v-med)/scale).clamp(-4,12)
                    self.assertTrue(torch.equal(a["extra"][:,0],v))
                    self.assertTrue(torch.equal(a["extra"][:,1],r/4))
                    self.assertTrue(torch.equal(a["extra"][:,6],med.expand_as(v)))
                else:
                    self.assertNotIn("extra",a)
                if i==j and (not m or j==l):
                    del a["meta"]["tile_factor"]
                    self.assertEqual(slot_info(s),slot_info(refs[i]))

    def test_checks(self):
        for field,value in (("k",16),("adapter","z3_m512"),("tile_views","WT"),
                            ("routes",["tile_111","tile_111"]),("panels",["dev3a"]),
                            ("micro_eval",1),("action","train"),("require_cache",False)):
            c=spec(True)
            c[field]=value
            with self.assertRaises(ValueError):
                validate(c)
        with self.assertRaises(ValueError):
            validate(dict(spec(False),routes=["tile_001"]))

    @unittest.skipUnless(os.environ.get("Z3_REPLAY")=="1","read-only Z2 endpoints")
    def test_real(self):
        from lt.records import ROOT,labels
        from lt.data import load_rows
        host=SimpleNamespace(n=256,side=448,taps=(16,),cache_dir=ROOT/"cache/vision-448",
                             device=torch.device("cpu"),hits=0,writes=0)
        runner=TileFactorHost(host)
        r=load_rows(ROOT/"manifests/dev1.jsonl")+load_rows(ROOT/"manifests/dev2.jsonl")
        anchors={}
        for plan in ("WW","TW"):
            d=labels("Z2-"+plan+"-e1_map")[0]
            with gzip.open(d/"layouts.jsonl.gz") as f:
                anchors[plan]={a["view_id"]:a["slots"] for a in map(json.loads,f) if a["route"]=="wide"}
        for row in r:
            pair=runner.images(row)
            for plan,name in (("WW","tile_000"),("TW","tile_111")):
                old=anchors[plan][row["view_id"]]
                slots=inputs(pair,name,64,spec(True))
                new=slot_info(slots)
                self.assertEqual(old[0],new[0])
                for key in ("idx","sources","feature_sha256"):
                    self.assertEqual(old[-1][key],new[-1][key])
        self.assertEqual(len(r),384)
        self.assertEqual((host.hits,host.writes,runner.tile_calls),(1152,0,0))

