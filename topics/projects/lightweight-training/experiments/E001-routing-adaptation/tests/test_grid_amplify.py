"""Input, geometry, null direction and frozen-cache tests for Z10."""
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch
from torch.nn import functional as F

from lt import grid_amplify as z
from lt.host import tensor_hash
from lt.learn import inputs


def deploy(j,base):
    return dict(**base,**j,side=448,taps=[16],ref_k=[16],slots=[0],start=0,stop=None,
                stride=1,fields=["vis","type","loc","binding"],init_sha256=z.A2)


class GridAmplify(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec=json.loads((Path(__file__).resolve().parents[1]/"configs/z10.json").read_bytes())

    def test_discrete(self):
        for k in (16,64):
            p=z.donors(k)
            self.assertEqual(sorted(p),list(range(k)))
            seen=set()
            x=0
            for _ in p:
                seen.add(x)
                self.assertNotEqual(x,p[x])
                x=p[x]
            self.assertEqual((len(seen),x),(k,0))
            idx=torch.arange(k)
            g={m:z.directions(idx,m) for m in z.MODES}
            torch.testing.assert_close(g["permute"],g["native"][list(p)])
            torch.testing.assert_close(g["native"],g["center"]+g["mean"])
            torch.testing.assert_close(g["native"],-g["reverse"])
            self.assertTrue(((g["native"]*g["turn"]).sum(-1)==0).all())

    def test_norm_and_probe(self):
        gen=torch.Generator().manual_seed(911)
        sample=lambda n,k:torch.randn((n,k),generator=gen,dtype=torch.float64)
        u=F.normalize(sample(16,64),dim=-1)
        w=sample(64,2)
        dual=w@torch.linalg.inv(w.T@w)
        slope=sample(64,2)/50
        xy=z.directions(torch.arange(16)*17,"native")
        v,_=z.rotate(u,xy,w,dual,slope,.12)
        r,_=z.rotate(u,-xy,w,dual,slope,.12)
        torch.testing.assert_close(v@w,u@w,atol=1e-11,rtol=0)
        torch.testing.assert_close(v.norm(dim=1),torch.ones_like(v[:,0]))
        torch.testing.assert_close((v-u).norm(dim=1),torch.full_like(v[:,0],.12))
        self.assertLess(float(((r-u)*(v-u)).sum(-1).max()),0)
        out,on=z.rotate(u,z.directions(torch.arange(16)*17,"mean"),w,dual,slope,.12)
        self.assertTrue(torch.equal(out,u))
        self.assertFalse(on.any())
        with self.assertRaises(ValueError):
            z.rotate(u,xy,w,dual,slope,3.)

    def test_frozen(self):
        for j in self.spec["jobs"]:
            c=deploy(j,self.spec["common"])
            z.validate(c)
            for d in (dict(coordinate_cue=True),dict(init_sha256="xxx"),dict(order="b"),dict(k=48),
                      dict(routes=["wide"]),dict(feature="map"),dict(panels=["test"])):
                with self.assertRaises(ValueError):
                    z.validate(dict(c,**d))

    @unittest.skipUnless(os.environ.get("Z10_CACHE")=="1","requires cached features")
    def test_inputs(self):
        from lt.data import load_rows
        from lt.locks import ROOT
        from lt.tile_views import TileHost
        host=SimpleNamespace(n=256,side=448,taps=(16,),cache_dir=ROOT/"cache/vision-448",
                             device=torch.device("cpu"),hits=0,writes=0)
        proxy=TileHost(host,"WW")
        cases=[]
        for row in load_rows(ROOT/"manifests/route.jsonl")[::96]:
            routes=proxy.images(row,must_hit=True)
            for j in self.spec["jobs"]:
                k=j["k"]
                c=deploy(j,self.spec["common"])
                orig=inputs(routes,"wide",k,dict(ref_k=[16]))
                for name in j["routes"]:
                    ref,q=inputs(routes,name,k,c)
                    for key in ("idx","z"):
                        self.assertTrue(torch.equal(ref[key],orig[0][key]))
                    self.assertTrue(torch.equal(q["idx"],orig[-1]["idx"]))
                    self.assertNotIn("extra",q)
                    info=q["meta"]["grid_amplify"]
                    self.assertEqual(info["original"],tensor_hash(orig[-1]["z"]))
                    self.assertEqual(tensor_hash(q["z"])==info["original"],info["held"]==k)
                    m=torch.tensor(info["measurements"],dtype=torch.float64)
                    self.assertEqual(m.shape,(k,7))
                    self.assertEqual(int((m[:,2]==0).sum()),info["held"])
                    cases.append([float((m[:,2]-m[:,3]).abs().max()),float(m[:,4].abs().max()),
                                  float(m[:,5:].abs().max())])
        self.assertEqual(host.writes,0)
        maxima=torch.tensor(cases).max(0).values
        print("Z10",len(cases),"dose norm probe",maxima.tolist())
        self.assertLess(float(maxima.max()),.01)
