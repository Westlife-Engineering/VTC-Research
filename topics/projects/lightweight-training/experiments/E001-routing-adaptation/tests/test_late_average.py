"""DScale5e CPU-only synthetic receipts, weight arithmetic, B3 and product-paired analyses."""
from contextlib import ExitStack
from copy import deepcopy
import json
import math
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
import torch

from lt import average_probe as p, late_average as a

if __package__:
    from .test_large_horizon import candidates, cohort
    from .test_scale_probe import Host, rows
else:
    from test_large_horizon import candidates, cohort
    from test_scale_probe import Host, rows


class Tiny(torch.nn.Module):
    def __init__(self, arch):
        super().__init__()
        self.v = torch.nn.Parameter(torch.zeros(2))
        self.register_buffer("counter", torch.tensor([3]))


def fixture():
    choice, branches = candidates()
    hashes = {}
    for i,(arch,arm,end) in enumerate(p.CELLS):
        name = f"DScale5-{arm}-{arch}"
        branch = branches[name]
        branch["summary"] = dict(label=name,arch=arch,panel=f"large_{arm}_3840",full_steps=end)
        ev = branch["evidence"]
        run = ev["checkpoints"][str(end)]["run"]
        d = p.ts.run_dir(run)
        d.mkdir(parents=True)
        ev.update(segments=[dict(run=run,first=673,last=end)],stream=name)
        for j,t in enumerate(p.STEPS):
            model = Tiny(arch)
            model.v.data.copy_(torch.tensor([10*i+j, float(j*j)]))
            path = d/f"step-{t:05d}.pt"
            torch.save(dict(step=t, stream=name, arch=arch, weights=model.state_dict(), opt=i+j), path)
            hashes[arch,arm,t] = p.digest(path)
            ev["checkpoints"][str(t)].update(run=run,file=p.digest(path),model=p.model_hash(model))
            ev["prefixes"][str(t)] = dict(events=8*t,questions=24*t,ref_tokens=384*t,query_tokens=1536*t,
                objects=5376+2*(t-672) if arm == "newnormal" else 5376,images=5376 if arm == "replay" else 8*t)
    for r in choice["candidate_weights"]:
        r[3] = hashes.get(tuple(r[:3]), r[3])
    for r in choice["decisions"]:
        r["selected"] = 1
    return choice,branches


def panel(choice):
    items, prototype = cohort()
    template = next(iter(prototype.values()))
    template["vis_hit"] = np.array([float(r["visibility"] != "visible") for r in items])
    cells = a.lc.endpoints(choice["decisions"])
    controls = {(arch,arm,z):cells[arch,arm,z] for arch,arm,_ in p.CELLS for z in a.POLICIES}
    keys = set(controls.values()) | {(arch,arm,a.AVG) for arch,arm,_ in p.CELLS}
    return items, controls, {k:deepcopy(template) for k in keys}


class LateAverage(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.use = stack.enter_context
        self.root = Path(self.use(tempfile.TemporaryDirectory()))
        self.use(patch.object(p.ts,"RUNS",self.root/"runs"))
        self.use(patch.object(p,"Adapter",Tiny))
        self.use(patch.object(p,"EXP",self.root))
        self.choice,self.branches = fixture()
        self.spec,self.points = p.release(self.choice,self.branches,dict(average_plan=p.PLAN))
        self.c = {**p.HOST,**self.spec["common"],**self.spec["jobs"][0],"soft_limit":1580,
                  "source_dir":str(self.root),"source_hash":"snapshot","commit":"commit"}

    def test_fp64_order_and_schema(self):
        states = [dict(v=torch.tensor([x]),counter=torch.tensor(8)) for x in (1e9,1.,-1e9)]
        result = p.average(states)
        self.assertTrue(torch.equal(result["v"],torch.tensor([1/3])))
        self.assertEqual(result["counter"].item(),8)
        self.assertEqual(states[0]["v"].item(),1e9)
        for edit in (dict(counter=torch.tensor(9)), dict(v=torch.tensor([1.],dtype=torch.double)),
                     dict(v=torch.tensor([1.,2.])), dict(v=torch.tensor([float("nan")])), dict(extra=0)):
            with self.assertRaises(ValueError):
                p.average(states[:2]+[dict(states[2],**edit)])
        with self.assertRaisesRegex(ValueError,"keys"):
            p.average(states[:2])

    def test_geometry_and_source_hashes(self):
        job = self.spec["jobs"][0]
        row = a.geometry(job)
        self.assertEqual(row["parameters"],2)
        self.assertAlmostEqual(row["avg_to_960"],math.hypot(1,5/3))
        self.assertAlmostEqual(row["avg_to_1056"],2/3)
        self.assertAlmostEqual(row["avg_to_1152"],math.hypot(1,7/3))
        self.assertAlmostEqual(row["end_to_960"],math.hypot(2,4))
        arch,run,stream,refs = p.inputs(job)
        for args in ((arch,run,"wrong",refs),("t320",run,stream,refs),(arch,run,stream,refs[::-1]),
                     (arch,run,stream,refs[:2]+((1152,refs[2][1],"wrong"),))):
            with self.assertRaises(ValueError):
                p.derive(*args)
        Path(job["init"]).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError,"checkpoint"):
            p.derive(*p.inputs(job))

    def test_release_and_admission(self):
        self.assertEqual((self.spec["reserve_gib"],len(self.spec["jobs"])),(8,6))
        for job in self.spec["jobs"]:
            p.validate(dict(self.c,**job), self.spec)
            self.assertNotIn("large_probe",job)
            self.assertNotIn("fit_choice",job)
            self.assertEqual(job["panels"],["a6_recheck"])
            self.assertEqual([s["step"] for s in job["average_sources"]],[960,1056,1152])
        for args in (("select","m512","camera",1152),("recheck","m512","camera",960),
                     ("recheck","t320","new",1152),("recheck","m512","camera",1152.)):
            with self.assertRaises(ValueError):
                p.plan(*args)
        for edit in (dict(label="DScale5-recheck-camera-m512-1152"),dict(init_sha256="wrong"),
                     dict(average_sources=self.spec["jobs"][1]["average_sources"]),dict(large_probe=True),
                     dict(fit_choice="wrong"),dict(panels=["a6_select"]),dict(average_weights="bad"),
                     dict(k=16),dict(micro_eval=1),dict(soft_limit=1581),dict(average_probe=1),
                     dict(fit_step=1152.),dict(slots=[1]),dict(parents=[]),dict(require_cache=False)):
            with self.subTest(edit=edit),self.assertRaises(ValueError):
                p.validate(dict(self.c,**edit),self.spec)
        other = deepcopy(self.branches)
        other[self.c["fit_owner"]]["evidence"]["checkpoints"]["960"]["run"] = self.spec["jobs"][1]["parents"][0]
        with self.assertRaisesRegex(ValueError,"segment"):
            p.release(self.choice,other,{})
        self.use(patch.object(p,"grid",return_value=(self.spec,self.points)))
        self.use(patch.object(p.ts,"source"))
        parent = self.use(patch.object(p.lp,"parent_snapshot",
                              return_value=dict(model=self.c["average_sources"][-1]["model"])))
        (self.root/"configs").mkdir()
        a.new(self.root/p.SPEC,self.spec)
        p.precheck(self.c)
        parent.assert_called_once_with(self.c)
        parent.return_value["model"] = self.c["average_weights"]
        with self.assertRaisesRegex(ValueError,"model"):
            p.precheck(self.c)

    def test_synthetic_b3_and_manifest(self):
        raw = [dict(r,category=i,supports=["x","y"],support_view_ids=["v","w"],support_group_ids=["s","t"])
               for i,r in enumerate(rows(24))]
        path = self.root/"a6_recheck.jsonl"
        path.write_text("".join(json.dumps(row)+"\n" for row in raw))
        c = dict(self.c,manifests={str(path):p.digest(path)})
        host = Host()
        host.device = "cpu"
        private = p.ts.private
        original = p.lp.frozen_init

        def mock_probe(module):
            probe = private(module)
            if module is p.lp:
                probe.SIZE = 24
                probe.note = lambda **kw: None
                probe.inputs = lambda *args: [dict(z=torch.arange(n),idx=torch.arange(n),meta={},sources=[])
                                               for n in (16,64)]
            return probe

        self.use(patch.object(p,"precheck"))
        self.use(patch.dict(p.lc.fp.LOCK,{p.PANEL:p.digest(path)}))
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
        with self.assertRaisesRegex(ValueError,"wrong average"):
            p.frozen_init(dict(c,average_weights="bad"),host)
        result = p.evaluate(host,raw,c,self.root,time.monotonic())
        self.assertEqual((result["fit_probe"],result["checkpoint"],result["predictions"]),(p.VERSION,1152,72))
        self.assertEqual(result["weights"],c["average_weights"])
        self.assertIs(p.lp.frozen_init,original)
        self.assertNotEqual(p.lp.VERSION,p.VERSION)
        answers = [json.loads(x) for x in (self.root/"pred.jsonl").read_text().splitlines()]
        self.assertEqual([x["route"] for x in answers[::3]],["global","div","pool"]*8)
        self.assertTrue(all(x["kr"]==[16] and x["kq"]==64 and x["kextra"]==0 for x in answers))

    def test_paired(self):
        items,controls,data = panel(self.choice)
        avg = data["m512","camera",a.AVG]
        avg["ce"][:24] = 2
        avg["singles"][[1,2,5]] = 1
        avg["vis_alarm"][[0,1,8]] = 1
        avg["vis_hit"][[0,8]] = 0
        avg["vis_hit"][1] = 1
        # One invalid answer changes strict correctness but does not trigger an alarm.
        avg["vis_hit"][4] = 0
        data["m512","camera",1152]["singles"][[2,6]] = 1
        data["m512","camera",960]["ce"][:] = .5
        result = a.paired(data,items,controls)
        self.assertEqual(len(result),144)

        def row(metric="ce",subset="all",contrast="average_minus_1152"):
            r, = (x for x in result if (x["arch"],x["mode"],x["metric"],x["subset"],x["contrast"]) ==
                  ("m512","camera",metric,subset,contrast))
            return r

        self.assertAlmostEqual(row()["delta"],1/12)
        self.assertAlmostEqual(row(contrast="average_minus_chosen")["delta"],1/12-.5)
        self.assertEqual(row(contrast="average_minus_chosen")["before_step"],960)
        w = a.fc.product_matrix([r["category"] for r in items])
        np.testing.assert_allclose([row()["lo"],row()["hi"]],a.fc.ci(w@avg["ce"]))
        hit = row("singles","visible")
        self.assertEqual((hit["n"],hit["corrected"],hit["regressed"],hit["draws"]),(288,2,1,2000))
        normal = row("vis_alarm","normal")
        self.assertEqual((normal["up"],normal["down"],normal["corrected"],normal["regressed"]),(2,0,0,3))
        self.assertEqual(row("vis_alarm","visible")["corrected"],1)
        avg["ce"][0] = np.nan
        with self.assertRaisesRegex(ValueError,"metric"):
            a.paired(data,items,controls)
        del data[p.CELLS[0]]
        with self.assertRaisesRegex(ValueError,"grid"):
            a.paired(data,items,controls)

    def test_cli_and_receipts(self):
        root = self.root
        old,select,scale,out = (root/"scores"/s for s in ("old","select","scale","dscale5e-out"))
        for d in (old,select,scale,root/"tmp",root/"configs",root/"tests"):
            d.mkdir(parents=True)
        for module in (a,a.horizon):
            self.use(patch.multiple(module,ROOT=root,EXP=root,SELECT=select,SCALE=scale))
        self.use(patch("lt.tail_probe.ROOT",root))
        self.use(patch.object(a,"disk"))
        self.use(patch.object(p,"grid",return_value=(self.spec,self.points)))
        self.use(patch.object(p.lp,"parent_snapshot",side_effect=lambda c:dict(model=c["average_sources"][-1]["model"])))
        self.use(patch.object(a.sc,"audit_receipt",return_value={}))
        self.use(patch("builtins.print"))
        (root/"tests/test_late_average.py").write_text("synthetic")
        items,controls,data = panel(self.choice)
        keys = sorted(set(controls.values()))
        refs = self.points
        sources = [dict(arch=x,mode=m,step=t,phase=m,checkpoint_sha256=refs[x,m,t]["file"],
                        run=str(i),label=str(i),parent=refs[x,m,t]["run"],weights=refs[x,m,t]["model"],reused=0)
                   for i,(x,m,t) in enumerate(keys)]
        selected = [[*k,refs[k]["file"]] for k in keys]
        old_data = {k:data[k] for k in keys}
        a.new(select/a.lc.RECEIPT,dict(selected_weights=selected,decisions=self.choice["decisions"]))
        a.new(scale/a.sc.RECEIPT,{})
        for d in (select,old):
            a.new(d/"branches.json",{})
        for name,records in (("sources",sources),("cost",[dict(cost=1)]),
                             ("metrics",a.horizon.metrics(items,old_data)),("comparisons",[dict(n=1)])):
            a.fc.save(old,name,records)
        a.new(old/"summary.json",dict(stage="recheck",version=p.lp.VERSION,choice=p.digest(select/a.lc.RECEIPT),
              scale=p.digest(scale/a.sc.RECEIPT),draws=2000,seed=20261228,modules=a.lc.modules(),
              outputs={f.name:p.digest(f) for f in old.iterdir()}))
        sha = p.digest(old/"summary.json")

        def historical(scale_file,receipt,points,locks,choice):
            self.assertEqual((scale_file,choice),(scale/a.sc.RECEIPT,select/a.lc.RECEIPT))
            locks.update({r["view_id"]:"trace" for r in items})
            return old_data,sources,[],[dict(cost=1)]

        def replay(d,stage,key,locks,choice,point,*,study):
            self.assertIsNone(choice)
            self.assertIs(study.PROBE,p)
            self.assertEqual(stage,"recheck")
            self.assertIn(key,p.CELLS)
            x,m,t = key
            self.assertNotEqual(point["model"],refs[key]["model"])
            return {p.PANEL:data[x,m,a.AVG]},dict(arch=x,mode=m,step=t,phase=m,run=d.name,label=d.name,
                          parent=point["run"],checkpoint_sha256=point["file"],weights=point["model"])

        collect = self.use(patch.object(a.lc,"collect",side_effect=historical))
        self.use(patch.object(a.sc,"cohort",return_value=(items,None)))
        self.use(patch.object(a.lc,"paired",return_value=[dict(n=1)]))
        self.use(patch.object(a.view_choice,"jobs",side_effect=lambda names:[root/x for x in names]))
        read_new = self.use(patch.object(a.view_choice,"new_run",side_effect=replay))
        self.use(patch.object(a,"evidence",side_effect=lambda r,j=None:dict(r,reused=int(j is None),gpu_hours=.1)))
        with patch.object(sys,"argv",["late_average","--write-configs"]):
            a.main()
            self.assertEqual(a.read(root/p.SPEC),self.spec)
            with self.assertRaisesRegex(ValueError,"new config"):
                a.main()
        collect.assert_not_called()
        args = ["late_average","--out",str(out),"--recheck",str(old),"--recheck-sha"]
        with patch.object(sys,"argv",args+["0"*64]),self.assertRaisesRegex(ValueError,"SHA"):
            a.main()
        collect.assert_not_called()
        with patch.object(sys,"argv",args+[sha]):
            old_data[keys[0]]["ce"][0] = .1
            with self.assertRaisesRegex(ValueError,"metrics.csv"):
                a.main()
            self.assertFalse(out.exists())
            read_new.assert_not_called()
            old_data[keys[0]]["ce"][0] = 0
            a.main()
            with self.assertRaisesRegex(ValueError,"fresh"):
                a.main()
        self.assertEqual(read_new.call_count,6)
        receipt = a.read(out/"summary.json")
        self.assertAlmostEqual(receipt["added_recheck_gpu_hours"],.6)
        self.assertAlmostEqual(receipt["reused_recheck_gpu_hours"],1.6)
        self.assertEqual(set(receipt["outputs"]),{"metrics.csv","sources.csv","geometry.csv","comparisons.csv"})
        for name,digest in receipt["outputs"].items():
            self.assertEqual(p.digest(out/name),digest)


if __name__ == "__main__":
    unittest.main()
