"""DScale6. Synthetic parents and DEV rows only, with temporary configuration paths."""
from contextlib import ExitStack, redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from lt import scale_deployment as sd


def specs(part=None,score=False):
    modes = sd.policies(part,score)
    parents = {key:dict(init=f"/fake/{sd.owner(a,m)}/step-{t:05d}.pt",init_sha256=sd.fit_read.sha(key))
               for key in sd.mapping(modes).values() for a,m,t in [key]}
    return sd.configurations(modes,parents)


def fixture(modes):
    panels = {p:[dict(category=str(i//4),visibility=v,group_id=p+str(i))
                 for i,v in enumerate(("visible","normal","invisible","visible")*4)]
              for p in ("dev1","dev2")}
    obs = {}
    for a,m,t,k in sd.rd.cells(sd.mapping(modes)):
        for route in sd.nt.ROUTES:
            data = obs[a,m,t,k,route] = []
            for i,r in enumerate(panels["dev1"]+panels["dev2"]):
                hit = int(a=="t320" and k==64 and
                          ((m=="dscale4_options" and i in ((0,3) if route=="wide" else (4,))) or
                           (m==sd.SHORT and route=="div" and i==8)))
                d = dict(ce=1.,vis_alarm=hit,singles=hit,vis_score=0.)
                if r["visibility"]=="visible":
                    d.update(dict.fromkeys(sd.nr.OUTCOMES["visible"],hit))
                data.append(d)
    return panels,obs


class Deployment(unittest.TestCase):
    def test_fixed_jobs(self):
        all_specs = specs()
        self.assertEqual(len(all_specs),6)
        labels = set()
        for part,n in zip(sd.PARTS,(6,8,6),strict=True):
            subset = specs(part)
            self.assertEqual(set(subset),{f"dscale6-{k}-{part}" for k in (16,64)})
            for file,spec in subset.items():
                self.assertEqual(spec,all_specs[file])
                self.assertEqual(len(spec["jobs"]),n)
                common = spec["common"]
                self.assertEqual((common["panels"],common["slots"],common["ref_k"],common["micro_eval"],
                                  common["routes"]),(["dev1","dev2"],[0],[16],4,["wide","div"]))
                self.assertEqual(common["fields"],["vis","type","loc","binding"])
                self.assertEqual(common["scale_deployment"],sd.PLAN)
                for j in spec["jobs"]:
                    self.assertEqual(set(j),{"init","init_sha256","arch","label","adapter"})
                    self.assertTrue(j["init"].endswith("step-01152.pt" if part=="dscale5" else "step-00672.pt"))
                    labels.add(j["label"])
        self.assertEqual(len(labels),40)
        self.assertEqual(sd.label("m512","base",384,16),"A2-low-original-384")
        self.assertRaises(ValueError,sd.label,"m512",sd.LONG,1056,64)
        self.assertRaises(ValueError,sd.label,"m128",sd.SHORT,672,64)
        self.assertRaises(ValueError,sd.label,"t320",sd.LONG,1152,32)

    def test_group_generation_and_combination(self):
        with tempfile.TemporaryDirectory() as root,patch.object(sd,"EXP",Path(root)),redirect_stdout(StringIO()):
            (Path(root)/"configs").mkdir()
            for part in ("dscale4","dscale5","dscale3"):
                sd.write_configs(specs(part))
            sd.write_configs(specs())
            self.assertEqual(len(sd.planned(specs())),40)
            d4 = sd.planned(specs("dscale4",True))
            self.assertEqual(len(d4),20)
            self.assertTrue(all("dscale4" in n or sd.SHORT in n for n in d4))
            wrong = specs("dscale3")
            wrong["dscale6-64-dscale3"]["jobs"][0]["init_sha256"] = "bad"
            self.assertRaises(ValueError,sd.write_configs,wrong)
            self.assertRaises(ValueError,sd.planned,wrong)

    def test_training_isolation(self):
        book = SimpleNamespace(keys=dict(objects={"a"},ref_objects={"b"},images={"v"},refs={"w"}))
        dev = dict(group_id="c",view_id="u",support_group_ids=["d"],support_view_ids=["z"])
        sd.isolated(book,[dev])
        for item in (dict(group_id="a"),dict(support_group_ids=["a"]),dict(view_id="w"),
                     dict(support_view_ids=["v"])):
            self.assertRaises(ValueError,sd.isolated,book,[dict(dev,**item)])

    def test_full_parent_link(self):
        modes = sd.policies("dscale5")
        rows = [dict(group_id="dev",view_id="dev",support_group_ids=["ref"],support_view_ids=["ref"])]
        ids = {sd.owner(a,m):sd.owner(a,m) for a,m in sd.mapping(modes)}
        records = {}
        def locked(a):
            name = sd.owner(a,"base")
            return sd.ROOT/"runs"/name,dict(label=name),{}
        for a,m,t in sd.mapping(modes).values():
            if m=="base":
                continue
            name,base = sd.owner(a,m),sd.owner(a,"base")
            prefix = dict(parent=base,checkpoint=base,weights=base)
            shared = sd.owner(a,"dscale3_new")
            prefix = dict(prefix=prefix,segments=[dict(run=shared)],parent=shared,checkpoint=shared,weights=shared)
            point = dict(candidate=True,run=name,file=name,model=name)
            evidence = dict(prefix=prefix,checkpoints={t:point},stream="s",segments=[dict(run=name)],
                            full_exposure=dict(events=t*8,questions=t*24,input_trace=m))
            summary = dict(label=name,arch=a,steps=480,full_steps=t,nonzero_lr=480,measured_changes=480,
                           full_nonzero_lr=t)
            book = SimpleNamespace(keys=dict(objects=set(),images=set(),ref_objects=set(),refs=set()))
            records[name] = summary,evidence,[],book,None
        with ExitStack() as stack,redirect_stdout(StringIO()):
            for obj,k,v in ((sd.fd,"registrations",lambda names:ids),(sd.sf,"locked_parent",locked),
                            (sd.fit_read,"weight",lambda path,name,a,t:(name,name)),
                            (sd,"read",lambda p:dict(model_hash=p.parent.name)),
                            (sd.lf,"audit",lambda d:records[d.name])):
                stack.enter_context(patch.object(obj,k,v))
            parents = sd.sources(modes,rows)
            self.assertEqual(len(parents),8)
            self.assertEqual(parents["t320",sd.LONG,1152]["runs"],
                             ["A6-original-t320","DScale3-new-t320","DScale5-replay-t320"])
            records["DScale5-camera-m512"][1]["prefix"]["checkpoint"] = "bad"
            self.assertRaisesRegex(ValueError,"DScale3-new ancestor",sd.sources,modes,rows)

    def test_controls_and_pairs(self):
        modes = sd.policies()
        panels,obs = fixture(modes)
        table = sd.analyze(panels,obs,modes,draws=30)
        self.assertEqual(len(table["primary"]),48)
        self.assertEqual(len(table["cases"]),44*32)
        def value(rows,name,control="",reference=""):
            v, = (r for r in rows if (r["policy"],r["effect"],r["control"],r["reference"],r["panel"],
                  r["metric"],r["subset"],r["k"],r["arch"])==("dscale4_options",name,control,reference,
                  "pooled","singles","visible",64,"t320"))
            return v
        gap = value(table["effects"],"gap")
        self.assertEqual((gap["up"],gap["down"],gap["n"],gap["products"]),(2,1,16,4))
        self.assertAlmostEqual(gap["delta"],1/16)
        replay = value(table["primary"],"change",sd.SHORT)
        self.assertEqual((replay["up"],replay["down"]),(3,1))
        self.assertAlmostEqual(replay["delta"],2/16)
        self.assertEqual(value(table["primary"],"change",sd.SHORT,"m512")["delta"],replay["delta"])
        self.assertTrue(all(r["control"]==sd.LONG for r in table["primary"] if r["step"]==1152))
        self.assertTrue(any(r["policy"]=="dscale5_newnormal" and r["control"]=="dscale5_camera"
                            for r in table["effects"]))
        self.assertTrue(all(r["value"]==.5 for r in table["counts"] if r["metric"]=="auc"))
        for part in sd.PARTS:
            subset = sd.policies(part,score=True)
            current = sd.analyze(panels,{k:v for k,v in obs.items() if k[1] in subset},subset,draws=30)
            self.assertEqual(current["primary"],[r for r in table["primary"] if r["policy"] in subset])
        panels["dev2"][0]["group_id"] = panels["dev1"][0]["group_id"]
        self.assertRaisesRegex(ValueError,"physical object",sd.analyze,panels,obs,modes)
        obs.popitem()
        self.assertRaisesRegex(ValueError,"coverage",sd.analyze,panels,obs,modes)

    def test_auc_missing_class(self):
        rows = sd.products("dev1","auc","visible_vs_both",np.zeros((3,2)),np.array(["a","a","b"]),
                           np.array([True,False,True]),[("m512","base",384,16,r) for r in sd.nt.ROUTES])
        first,second = rows
        self.assertEqual(first["gap"],0.)
        self.assertIsNone(second["gap"])
        self.assertIsNone(second["wide"])
