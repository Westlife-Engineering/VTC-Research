"""Synthetic DScale5c release, isolated B3 replay, receipt checks and paired estimates."""
from contextlib import ExitStack
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
import torch

from lt import horizon_probe as p, large_horizon as h
from lt.learn import model_hash

if __package__:
    from .test_scale_probe import Host, rows
else:
    from test_scale_probe import Host, rows


def candidates():
    grid = [dict(arch=a,mode=m,step=t,ce=1. if t == 960 else 2.)
            for a in p.NETS for m in p.ARMS for t in p.STEPS]
    for r in grid:
        if r["mode"] == "replay" and r["step"] == 1152:
            r["ce"] = .75
    branches,refs = {},[]
    for i,(a,m,t) in enumerate(p.lc.candidates()):
        rid = f"20001212T123456Z-gpu41-{i:032x}"
        point = dict(run=rid,model=f"{i:064x}",file=f"{100+i:064x}",candidate=True)
        if (a,m,t) == p.CELLS[0]:
            point["model"] = model_hash(Host.model)
        refs.append([a,m,t,point["file"]])
        name = ("DScale3" if m=="new" else "DScale5")+f"-{m}-{a}"
        branch = branches.setdefault(name,dict(evidence=dict(checkpoints={})))
        branch["evidence"]["checkpoints"][str(t)] = point
    for a,m,t in h.KEYS:
        evidence = branches[f"DScale5-{m}-{a}"]["evidence"]
        parent = branches[f"DScale3-new-{a}"]["evidence"]["checkpoints"]["672"]
        evidence["prefix"] = dict(parent=parent["run"],checkpoint=parent["file"],weights=parent["model"],step=672)
        evidence["prefixes"] = {"960":dict(events=7680,questions=23040,ref_tokens=368640,query_tokens=1474560,
                                      objects=5952 if m=="newnormal" else 5376,images=5376 if m=="replay" else 7680)}
    decisions = [dict(arch=a,mode=m,step=1152 if m=="replay" else 960) for a in p.NETS for m in p.ARMS]
    choice = dict(grid=grid,decisions=decisions,required=list(p.REUSED),candidate_weights=refs)
    return choice,branches


def cohort():
    items = [dict(r,category=i//24) for i,r in enumerate(rows(576))]
    fields = ("ce","vis_ce","loc_ce","type_ce","hit","vis_alarm","singles","type_hit","loc_hit",
              "joint_strict","type_strict","loc_strict","brier","confidence","menu_hit","invalid","vis_score")
    return items,{k:{f:np.zeros(576) for f in fields} for k in h.KEYS}


class Horizon(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.use = stack.enter_context
        self.root = Path(self.use(tempfile.TemporaryDirectory()))
        self.use(patch.object(p.ts,"RUNS",self.root/"runs"))
        self.choice,self.branches = candidates()
        self.spec,self.points,self.curve = p.release(self.choice,self.branches,dict(horizon_plan=p.PLAN))
        self.c = {**p.HOST,**self.spec["common"],**self.spec["jobs"][0],"soft_limit":1580,
                  "source_dir":str(self.root),"source_hash":"snapshot","commit":"commit"}

    def test_shared_choice_and_overlap(self):
        self.assertEqual(len(self.points),32)
        self.assertEqual([r["physical"] for r in self.curve],[2,6,6,6,6,6])
        self.assertEqual([r["ce"] for r in self.curve],[2.,2.,2.,1.,2.,4.75/3])
        grid = self.choice["grid"]
        for r in grid:
            if r["step"] == 864:
                r["ce"] = 1.
        self.assertEqual(p.horizon(grid)[1],dict(ce=864,m512=864,t320=864))
        with self.assertRaisesRegex(ValueError,"horizon"):
            p.release(self.choice,self.branches,{})
        for bad in (grid[:-1],grid+[grid[0]],[dict(grid[0],ce=3.)]+grid[1:],
                    [dict(grid[0],ce=np.nan)]+grid[1:]):
            with self.assertRaises(ValueError):
                p.horizon(bad)
        choice,branches = candidates()
        with self.assertRaisesRegex(ValueError,"overlap"):
            p.release(dict(choice,required=h.KEYS),branches,{})
        branches["DScale5-camera-t320"]["evidence"]["prefix"]["checkpoint"] = "changed"
        with self.assertRaisesRegex(ValueError,"checkpoint"):
            p.release(choice,branches,{})

    def test_admission(self):
        self.assertEqual(len(self.spec["jobs"]),2)
        for job in self.spec["jobs"]:
            self.assertNotIn("large_probe",job)
            self.assertNotIn("fit_choice",job)
            self.assertEqual(job["large_arm"],"replay")
            p.validate(dict(self.c,**job),self.spec)
        for args in (("select","m512","replay",960),("recheck","m512","camera",960),
                     ("recheck","t320","replay",1152),("recheck","t320","replay",960.)):
            with self.assertRaises(ValueError):
                p.plan(*args)
        for change in (dict(label="DScale5-recheck-replay-m512-960"),dict(init_sha256="wrong"),
                       dict(large_probe=p.lp.VERSION),dict(fit_choice="wrong"),dict(panels=["a6_select"]),
                       dict(horizon_probe=1),dict(k=16),dict(micro_eval=1),dict(soft_limit=1581),
                       dict(fit_step=960.),dict(slots=[1]),dict(seed=3),dict(parents=[])):
            with self.subTest(change=change),self.assertRaises(ValueError):
                p.validate(dict(self.c,**change),self.spec)
        self.use(patch.object(p,"EXP",self.root))
        self.use(patch.object(p,"grid",return_value=(self.spec,self.points,self.curve)))
        self.use(patch.object(p.ts,"source"))
        parent = self.use(patch.object(p.lp,"parent_snapshot",return_value=dict(model=self.c["horizon_weights"])))
        (self.root/"configs").mkdir()
        h.new(self.root/p.SPEC,self.spec)
        p.precheck(self.c)
        parent.assert_called_once_with(self.c)
        parent.return_value = dict(model="bad")
        with self.assertRaisesRegex(ValueError,"model"):
            p.precheck(self.c)

    def test_synthetic_b3(self):
        raw = [dict(r,category=i,supports=["x","y"],support_view_ids=["v","w"],support_group_ids=["s","t"])
               for i,r in enumerate(rows(24))]
        path = self.root/"a6_recheck.jsonl"
        path.write_text("".join(json.dumps(row)+"\n" for row in raw))
        c = dict(self.c,manifests={str(path):p.digest(path)})
        host = Host()
        private = p.ts.private
        original = p.lp.precheck

        def mock_probe(module):
            probe = private(module)
            probe.SIZE = 24
            probe.note = lambda **kw: None
            probe.frozen_init = lambda *args: host.model
            probe.inputs = lambda *args: [dict(z=torch.arange(n),idx=torch.arange(n),meta={},sources=[])
                                           for n in (16,64)]
            return probe

        self.use(patch.object(p,"precheck"))
        self.use(patch.dict(p.fp.LOCK,{p.PANEL:p.digest(path)}))
        self.use(patch.object(p.ts,"private",side_effect=mock_probe))
        self.use(patch.object(torch.cuda,"max_memory_allocated",return_value=0))
        cpu = deepcopy(raw)
        for row in cpu:
            for k in ("supports","support_view_ids","support_group_ids"):
                row[k] = row[k][:1]
        self.assertEqual(p.check_lock(c,cpu),[(p.PANEL,i) for i in range(24)])
        cpu[0]["questions"]["vis"]["prompt"] = "changed"
        with self.assertRaisesRegex(ValueError,"rows"):
            p.check_lock(c,cpu)
        result = p.evaluate(host,raw,c,self.root,time.monotonic())
        self.assertEqual((result["fit_probe"],result["checkpoint"],result["predictions"]),(p.VERSION,960,72))
        self.assertIs(p.lp.precheck,original)
        self.assertNotEqual(p.lp.VERSION,p.VERSION)
        answers = [json.loads(x) for x in (self.root/"pred.jsonl").read_text().splitlines()]
        self.assertEqual([x["route"] for x in answers[::3]],["global","div","pool"]*8)
        self.assertTrue(all(x["kr"]==[16] and x["kq"]==64 and x["kextra"]==0 for x in answers))

    def test_product_draws_and_interactions(self):
        items,data = cohort()
        camera = data["m512","camera",960]
        camera["ce"][:24] = 2
        data["t320","replay",960]["ce"] += 1
        camera["singles"][[1,2,5]] = 1
        data["m512","replay",960]["singles"][[2,6]] = 1
        camera["vis_alarm"][[0,1,8]] = 1
        result = h.paired(data,items)
        self.assertEqual(len(result),54)

        def row(arch="m512",metric="ce",subset="all",contrast="camera_minus_replay"):
            r, = (x for x in result if (x["arch"],x["metric"],x["subset"],x["contrast"]) ==
                  (arch,metric,subset,contrast))
            return r

        self.assertAlmostEqual(row()["delta"],1/12)
        self.assertAlmostEqual(row(contrast="newnormal_minus_camera")["delta"],-1/12)
        ix = row(arch="interaction")
        self.assertAlmostEqual(ix["delta"],-1-1/12)
        w = h.fc.product_matrix([r["category"] for r in items])
        np.testing.assert_allclose([ix["lo"],ix["hi"]],h.fc.ci(w@(-1-camera["ce"])))
        hit = row(metric="singles",subset="visible")
        self.assertEqual((hit["n"],hit["up"],hit["down"],hit["draws"]),(288,2,1,2000))
        for state,n in (("normal",2),("visible",1),("invisible",0)):
            self.assertEqual(row(metric="vis_alarm",subset=state)["up"],n)
        camera["ce"][0] = np.nan
        with self.assertRaisesRegex(ValueError,"metric"):
            h.paired(data,items)
        del data[p.CELLS[0]]
        with self.assertRaisesRegex(ValueError,"grid"):
            h.paired(data,items)

    def test_cli_and_dscale5_receipt(self):
        root = self.root
        old,select,scale,out = (root/"scores"/s for s in ("old","select","scale","out"))
        for d in (old,select,scale,root/"tmp",root/"configs",root/"tests"):
            d.mkdir(parents=True)
        self.use(patch.multiple(h,ROOT=root,EXP=root,SELECT=select,SCALE=scale))
        self.use(patch("lt.tail_probe.ROOT",root))
        self.use(patch.object(h,"disk"))
        self.use(patch.object(p,"grid",return_value=(self.spec,self.points,self.curve)))
        self.use(patch.object(p.lp,"parent_snapshot",side_effect=lambda c:dict(model=c["horizon_weights"])))
        self.use(patch.object(h.sc,"audit_receipt",return_value={}))
        self.use(patch("builtins.print"))
        (root/"tests/test_large_horizon.py").write_text("synthetic")
        items,data = cohort()
        refs = self.points
        controls = [dict(arch=a,mode=m,step=t,phase=m,checkpoint_sha256=refs[a,m,t]["file"],
                         run=str(i),label=str(i),parent=refs[a,m,t]["run"],weights=refs[a,m,t]["model"],reused=0)
                    for i,(a,m,t) in enumerate(p.REUSED)]
        selected = [[a,m,t,refs[a,m,t]["file"]] for a,m,t in p.REUSED]
        old_data = {k:data[k] for k in p.REUSED}
        h.new(select/h.lc.RECEIPT,dict(selected_weights=selected,decisions=[]))
        h.new(scale/h.sc.RECEIPT,{})
        for d in (select,old):
            h.new(d/"branches.json",{})
        for name,records in (("sources",controls),("cost",[dict(cost=1)]),
                             ("metrics",h.metrics(items,old_data)),("comparisons",[dict(n=1)])):
            h.fc.save(old,name,records)
        h.new(old/"summary.json",dict(stage="recheck",version=p.lp.VERSION,choice=p.digest(select/h.lc.RECEIPT),
              scale=p.digest(scale/h.sc.RECEIPT),draws=2000,seed=20261228,modules=h.lc.modules(),
              outputs={f.name:p.digest(f) for f in old.iterdir()}))
        sha = p.digest(old/"summary.json")

        def historical(scale_file,receipt,points,locks,choice):
            self.assertEqual((scale_file,choice),(scale/h.sc.RECEIPT,select/h.lc.RECEIPT))
            locks.update({r["view_id"]:"trace" for r in items})
            return old_data,controls,[],[dict(cost=1)]

        def replay(d,stage,key,locks,choice,point,*,study):
            self.assertIsNone(choice)
            self.assertIs(study.PROBE,p)
            self.assertEqual(stage,"recheck")
            self.assertIn(key,p.CELLS)
            a,m,t = key
            return {p.PANEL:data[key]},dict(arch=a,mode=m,step=t,phase=m,run=d.name,label=d.name,
                          parent=point["run"],checkpoint_sha256=point["file"],weights=point["model"])

        collect = self.use(patch.object(h.lc,"collect",side_effect=historical))
        self.use(patch.object(h.sc,"cohort",return_value=(items,None)))
        self.use(patch.object(h.lc,"paired",return_value=[dict(n=1)]))
        self.use(patch.object(h.view_choice,"jobs",side_effect=lambda names:[root/x for x in names]))
        read_new = self.use(patch.object(h.view_choice,"new_run",side_effect=replay))
        self.use(patch.object(h,"evidence",side_effect=lambda r:dict(r,reused=int(r["mode"]!="replay"),gpu_hours=.1)))
        with patch.object(sys,"argv",["large_horizon","--write-configs"]):
            h.main()
            self.assertEqual(h.read(root/p.SPEC),self.spec)
            with self.assertRaisesRegex(ValueError,"new config"):
                h.main()
        collect.assert_not_called()
        args = ["large_horizon","--out",str(out),"--recheck",str(old),"--recheck-sha"]
        with patch.object(sys,"argv",args+["0"*64]),self.assertRaisesRegex(ValueError,"SHA"):
            h.main()
        collect.assert_not_called()
        with patch.object(sys,"argv",args+[sha]):
            old_data[p.REUSED[0]]["ce"][0] = .1
            with self.assertRaisesRegex(ValueError,"metrics.csv"):
                h.main()
            self.assertFalse(out.exists())
            read_new.assert_not_called()
            old_data[p.REUSED[0]]["ce"][0] = 0
            h.main()
            with self.assertRaisesRegex(ValueError,"fresh"):
                h.main()
        self.assertEqual(read_new.call_count,2)
        receipt = h.read(out/"summary.json")
        self.assertEqual(receipt["added_recheck_gpu_hours"],.2)
        self.assertEqual(receipt["reused_recheck_gpu_hours"],.4)
        self.assertEqual(set(receipt["outputs"]),{"metrics.csv","sources.csv","curve.csv","comparisons.csv"})
        for name,digest in receipt["outputs"].items():
            self.assertEqual(p.digest(out/name),digest)
        (old/"cost.csv").write_text("drift")
        with self.assertRaisesRegex(ValueError,"outputs"):
            h.accepted(old,sha)


if __name__ == "__main__":
    unittest.main()
