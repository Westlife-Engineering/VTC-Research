import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from e002 import inc_normal_axis_check as check
from e002.runlog import tensor_digest

w = check.w


class NormalAxisTests(unittest.TestCase):
    def test_continuation_header(self):
        child,parent = Path("child"),Path("parent")
        pairs = child/"work/normalaxis01/axisadR1-00/pairs.json"
        files = {k:"hash" for k in w.C3_FILES}
        with patch.object(w,"history",return_value=parent) as history, \
             patch.object(w,"digest",side_effect=str),patch.object(w.base,"digest",side_effect=str), \
             patch.object(w.base.restore,"digest",side_effect=str):
            cfg = w.NormalAxis.__new__(w.NormalAxis).header(child/"dataset",pairs,"R1","ad",files)
        history.assert_called_once_with(child)
        self.assertEqual(cfg["source"],str(child/"dataset"))
        self.assertIn("e002/inc_resume.py",cfg["files"])
        self.assertNotIn("e002/inc_resume.py",w.FILES)  # C6 archive
        for old in (cfg["parent"],cfg["parent"]["parent"]):
            self.assertEqual(old["source"],str(parent/"dataset"))
            self.assertEqual(old["pairs"],str(pairs))
        self.assertTrue(all(Path(p).is_relative_to(parent/"summary")
                            for p in cfg["parent"]["parent"]["parents"].values()))

    def test_sites(self):
        choices = {"p":dict(a="1",b="2",c="3",d="4")}
        self.assertEqual(w.sites("p","R1",choices),dict(a="1",o="3",w="2"))
        self.assertEqual(w.sites("p","R2",choices),dict(a="3",o="1",w="4"))
        choices["p"]["d"] = "1"
        with self.assertRaisesRegex(ValueError,"collision"):
            w.sites("p","R2",choices)
        self.assertTrue(all((w.EXP/k).is_file() for k in w.FILES))

    def test_geometry(self):
        cells = list(range(192))
        g = torch.Generator().manual_seed(123)
        def pair():
            x = torch.randn((len(cells),3584),generator=g).bfloat16()
            return x,(x.float()+.1*torch.randn(x.shape,generator=g)).bfloat16()
        x,y = pair()
        variants,doc = w.op.build(x,y,cells,{k:pair() for k in "aow"})
        study = w.NormalAxis.__new__(w.NormalAxis)
        records = study.validate(doc,cells,tensor_digest(x),tensor_digest(y),{},"ad","R1","p")
        self.assertEqual(set(records),set(study.arms))
        meta = dict(model="ad",support="R1",region="p",role="N",rows=len(cells),pair_id="p")
        doses = [dict(meta,arm=a,**z) for a,z in records.items()]
        tbl = list(check.geometry(doses,1))
        self.assertEqual(len(tbl),10)
        for row in tbl:
            a = row["arm"]
            self.assertEqual(records[a]["sha"],tensor_digest(variants[a]))
            self.assertAlmostEqual(records[a]["cos"],row["natural_cos_mean"])
            self.assertEqual(row["passed"],1)
            self.assertEqual(row["total"],192)
            self.assertLess(abs(row["ratio"]-1),.01)
            self.assertGreater(row["cos_delta_mean"]*(1 if a[1]=="p" else -1),0)
        doses[-1]["effective_rows"] = 12
        self.assertEqual(sum(z["passed"] for z in check.geometry(doses,1)),9)
        with self.assertRaisesRegex(ValueError,"cohort"):
            list(check.geometry(doses+doses,2))

    def test_physical_reuse(self):
        study = w.NormalAxis.__new__(w.NormalAxis)
        study.previous = None
        study.digest_index = {}
        study.choices = {"p":dict(a="1",b="2",c="3",d="4")}
        study.refs = {("ad",k):("pix",k) for k in "1234"}
        study.sample = SimpleNamespace(support_rows={k:dict(image_sha256=k) for k in "1234"})
        trial = dict(pair_id="p",truth=[1],placebo=[3])
        entry = dict(support="R1",model="ad",ref_z_sha="1")
        donors = {}
        for k,rid in w.sites("p","R1",study.choices).items():
            donors[k] = dict(ref=rid,image=rid,pixels="pix",visual=dict(hashes=dict(a=dict(z=rid)),ref_z="1"),
                            rows={g:dict(x=g+"x",y=g+"y") for g in w.base.REGIONS})
        regions = {g:dict(witness=dict(donors={k:v["rows"][g] for k,v in donors.items()}))
                   for g in w.base.REGIONS}

        def call(j):
            z = dict(regions=regions,trace=dict(reuse=bool(j),counts=dict(n=1 if j else 4),s9={},donors=donors))
            return study.physical(z,entry,trial,{},{},w.SIDES[j],"")
        with patch.object(w.base.vision,"check_trace"),patch.object(check.c,"verify_item"), \
             patch.object(w,"reads",side_effect=lambda a,t,n:dict(n=n)):
            self.assertEqual(call(0),dict(n=4))
            self.assertEqual(call(1),dict(n=1))
            self.assertIsNone(study.previous)
            self.assertEqual(len(study.digest_index),3)
            with self.assertRaisesRegex(ValueError,"inconsistent"):
                call(1)
            donors["w"]["visual"]["ref_z"] = "4"
            with self.assertRaisesRegex(ValueError,"provenance"):
                call(0)
