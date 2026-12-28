"""DScale10 synthetic admission, B3 replay, observed effects and paired intervals."""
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

from lt import tilt_probe as p, tilt_score as s
from lt.learn import model_hash
if __package__:
    from .test_scale_probe import Host, rows
else:
    from test_scale_probe import Host, rows


def one(items, **keys):
    item, = (x for x in items if all(x[k] == v for k,v in keys.items()))
    return item


def fixture():
    # H has just one product with invisible negatives, so some draws are undefined.
    labels = ["visible"]*12
    cohort = []
    for j,n in enumerate([6]+[12]*8+[3]*14+[0]):
        for state in labels+["normal"]*n+["invisible"]*(12-n):
            i = len(cohort)
            cohort.append(dict(visibility=state,category=f"p{j:02}",view_id=i,object_id=i,group_id=i))
    states,ix = s.sr.panel(cohort)
    high = (ix < 9).astype(float)
    data = {}
    for a,m,t in s.KEYS:
        z = {"sharpen":high,"new":np.zeros(576),"soften":-high if a == "m512" else states=="visible"}[m]
        fields = ("ce","vis_ce","loc_ce","type_ce","hit","vis_alarm","vis_hit","singles","type_hit",
                  "loc_hit","joint_strict","type_strict","loc_strict","brier","confidence","menu_hit","invalid")
        data[a,m,t] = dict({k:np.zeros(576) for k in fields},vis_score=z.astype(float))
    return cohort,data


class Probe(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        runs = patch.object(p.ts,"RUNS",self.root/"runs")
        runs.start()
        self.addCleanup(runs.stop)
        self.reports = {}
        for i,(a,m,t) in enumerate(p.CELLS):
            name = f"DScale10-{m}-{a}"
            saved = dict(run=f"20001212T123456Z-gpu41-{i:032x}",file=f"{i+10:064x}",
                         model=model_hash(Host.model) if not i else f"{i:064x}")
            self.reports[name] = dict(label=name,arch=a,mode=m,saved=saved)
        self.spec = p.release(self.reports,dict(tilt_plan=p.PLAN))
        self.c = dict(**p.HOST,**self.spec["common"],**self.spec["jobs"][0],soft_limit=1580,
                      source_dir=str(self.root),source_hash="snapshot",commit="commit")

    def test_grid_and_admission(self):
        self.assertEqual(len(self.spec["jobs"]),4)
        p.validate(self.c,self.spec)
        for args in (("select","m512","soften",672),("recheck","t320","new",672),
                     ("recheck","t320","soften",576),("recheck","t320","sharpen",672.)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                p.plan(*args)
        for change in (dict(init_sha256="bad"),dict(tilt_weights="bad"),dict(fit_choice="bad"),
                       dict(k=16),dict(panels=["a6_select"]),dict(seed=17),dict(tilt_probe=1),
                       dict(soft_limit=1581),dict(slots=[1]),dict(tilt_mode="sharpen"),dict(parents=[])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                p.validate(dict(self.c,**change),self.spec)
        a,b,*_ = self.reports.values()
        a["saved"] = b["saved"]
        with self.assertRaisesRegex(ValueError,"duplicate"):
            p.release(self.reports,{})

    def test_synthetic_b3(self):
        raw = [dict(r,category=i,supports=["x","y"],support_view_ids=["v","w"],support_group_ids=["s","t"])
               for i,r in enumerate(rows(24))]
        path = self.root/"a6_recheck.jsonl"
        path.write_text("".join(json.dumps(row)+"\n" for row in raw))
        c = dict(self.c,manifests={str(path):p.digest(path)})
        host = Host()
        private = p.ts.private

        def mock_probe(module):
            probe = private(module)
            probe.SIZE = 24
            probe.note = lambda **kw: None
            probe.frozen_init = lambda *args: host.model
            probe.inputs = lambda *args: [dict(z=torch.arange(n),idx=torch.arange(n),meta={},sources=[])
                                           for n in (16,64)]
            return probe

        with patch.object(p,"precheck"),patch.dict(p.fp.LOCK,{p.PANEL:p.digest(path)}), \
             patch.object(p.ts,"private",side_effect=mock_probe),patch.object(torch.cuda,"max_memory_allocated",return_value=0):
            cpu = deepcopy(raw)
            for row in cpu:
                for k in ("supports","support_view_ids","support_group_ids"):
                    row[k] = row[k][:1]
            self.assertEqual(p.check_lock(c,cpu),[(p.PANEL,i) for i in range(24)])
            cpu[0]["questions"]["vis"]["prompt"] = "changed"
            with self.assertRaisesRegex(ValueError,"rows"):
                p.check_lock(c,cpu)
            result = p.evaluate(host,raw,c,self.root,time.monotonic())
        self.assertEqual((result["fit_probe"],result["checkpoint"],result["predictions"]),(p.VERSION,672,72))
        self.assertNotEqual(p.sp.VERSION,p.VERSION)
        with patch.object(p,"worker") as worker:
            worker.return_value.evaluate.return_value = dict(weights="unmatched")
            with self.assertRaisesRegex(ValueError,"weights"):
                p.evaluate(host,raw,c,self.root,time.monotonic())

    def test_cli_and_receipts(self):
        # All file reads other than module hashes are redirected to synthetic receipts.
        d = self.root
        parent,training = d/"scores/old",d/"scores/training"
        for path in (d/"records",d/"scores/dscale10-prereg",d/"provenance",d/"configs",d/"tests",
                     d/"tmp",parent,training):
            path.mkdir(parents=True)
        for base in (d/"records",d/"scores/dscale10-prereg"):
            (base/"TILT-EVAL.md").write_text("synthetic")
        for name in ("model.json","pip.freeze"):
            (d/"provenance"/name).write_text("synthetic")
        h = p.digest(d/"records/TILT-EVAL.md")
        (d/"tests/test_tilt_score.py").write_text("synthetic")
        choice = parent/"choice.json"
        s.new(choice,{})
        s.new(parent/"summary.json",dict(choice=p.digest(choice)))
        s.new(training/"summary.json",{})
        cohort,data = fixture()
        sources = [dict(reused=int(m=="new"),gpu_hours=.25) for _,m,_ in s.KEYS]
        out = d/"scores/dscale10-recheck"
        with ExitStack() as stack:
            use = stack.enter_context
            use(patch.multiple(p,ROOT=d,EXP=d,TRAINING=training,PLAN=h))
            use(patch.multiple(s,ROOT=d,EXP=d))
            use(patch.multiple(p.ts.ft,HOST=h,ENV=h))
            use(patch.multiple(s.sr,CHOICE=choice,RECHECK=parent,SHA=p.digest(parent/"summary.json")))
            use(patch.object(p.tt,"accepted",return_value=self.reports))
            use(patch.object(s,"disk"))
            collect = use(patch.object(s,"collect",return_value=(cohort,data,sources,"trace")))
            use(patch.object(s.pd,"split",return_value=np.arange(24)<9))
            use(patch("builtins.print"))
            with patch.object(sys,"argv",["tilt_score","--write-configs"]):
                s.main()
            collect.assert_not_called()
            use(patch.object(sys,"argv",["tilt_score","--out",str(out)]))
            s.main()
            receipt = p.read(out/"summary.json")
            self.assertEqual(receipt["added_recheck_gpu_hours"],1)
            self.assertEqual(receipt["reused_recheck_gpu_hours"],.5)
            self.assertEqual(len(receipt["outputs"]),5)
            for name,sha in receipt["outputs"].items():
                self.assertEqual(p.digest(out/name),sha)
            (training/"summary.json").write_text('{"changed":true}')
            with patch.object(sys,"argv",["tilt_score","--out",str(d/"scores/other")]), \
                 self.assertRaisesRegex(ValueError,"configuration"):
                s.main()
            (parent/"summary.json").write_text("{}")
            with self.assertRaisesRegex(ValueError,"DScale3 receipt"):
                p.grid()


class Score(unittest.TestCase):
    def test_control_replay(self):
        cohort,fixture_data = fixture()
        data = {k:v for k,v in fixture_data.items() if k[1] == "new"}
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            d = Path(tmp)
            choice = d/"choice.json"
            s.new(choice,dict(a6=str(d)))
            sources = []
            for j,(a,m,t) in enumerate([("m512","original",384),*data]):
                rid = f"20001212T123456Z-gpu41-{j:032x}"
                (d/rid).mkdir()
                s.new(d/rid/"config.json",{})
                sources.append(dict(arch=a,mode=m,step=t,run=rid))
            s.fc.save(d,"sources",sources)
            s.fc.save(d,"metrics",[dict(arch=a,mode=m,step=t,**s.fc.line(cohort,v,s.PANEL,"all"))
                                   for (a,m,t),v in data.items()])
            use = stack.enter_context
            use(patch.multiple(s.sr,CHOICE=choice,RECHECK=d))
            use(patch.object(p.ts,"RUNS",d))
            use(patch.object(s.sr.prior,"verified",return_value=(data,sources,cohort)))
            use(patch.object(s.fr,"parse",return_value=(None,sources[0])))
            use(patch.object(s.sc,"source"))
            (d/"first").mkdir()
            _,_,controls,meta = s.history(d/"first")
            self.assertEqual(set(controls),set(data))
            self.assertEqual(meta,sources[1:])
            data["m512","new",672]["ce"][5] = 1
            (d/"second").mkdir()
            with self.assertRaisesRegex(ValueError,"metrics.csv"):
                s.history(d/"second")

    def test_directions(self):
        cohort,data = fixture()
        high = np.arange(24)<9
        with patch.object(s.pd,"split",return_value=high):
            counts,effects,groups = s.directional(data,cohort)
            ref = {(a,dict(soften="matched",sharpen="random")[m],t):data[a,m,t] for a,m,t in p.CELLS}
            _,baseline,_ = s.pd.analysis(ref,cohort,balance=True)
        for r in baseline:
            key = r["contrast"].replace("matched","soften").replace("random","sharpen")
            self.assertIn(dict(r,contrast=key,step=672),effects)
        self.assertEqual([len(groups[k]) for k in ("H","L")],[9,15])
        self.assertEqual(len(counts),72)
        self.assertEqual(len(effects),216)
        key = dict(arch="m512",negatives="both",direction="LH")
        tied = one(counts,arm="new",**key)
        self.assertEqual((tied["pairs"],tied["ties"],tied["auroc"]),(19440,19440,.5))
        contrast = "soften_minus_sharpen"
        for direction,expected in (("LH",1),("HL",-1),("signed",-2),("absolute",0)):
            item = one(effects,contrast=contrast,**dict(key,direction=direction))
            self.assertEqual((item["value"],item["lo"],item["hi"]),(expected,)*3)
        self.assertEqual(one(effects,contrast=contrast,**dict(key,arch="t320",direction="absolute"))["value"],-1)
        sparse = one(effects,contrast=contrast,**dict(key,negatives="invisible"))
        self.assertEqual(sparse["draws"],np.count_nonzero(s.pd.weights(high)["H"][1:,0]))
        self.assertLess(sparse["draws"],2000)
        self.assertEqual(one(effects,contrast="sharpen_minus_new",**key)["value"],-.5)

    def test_paired(self):
        cohort,data = fixture()
        x = data["m512","soften",672]
        x["singles"][[0,1,2]] = 1
        data["m512","sharpen",672]["singles"][[2,3]] = 1
        x["vis_alarm"][12:14] = 1
        x["ce"][:120] = 2
        pairs = s.paired(data,cohort)
        key = dict(arch="m512",contrast="soften_minus_sharpen")
        hit = one(pairs,metric="singles",subset="visible",**key)
        self.assertEqual((hit["n"],hit["up"],hit["down"]),(288,2,1))
        self.assertAlmostEqual(hit["delta"],1/288)
        self.assertEqual(one(pairs,metric="vis_alarm",subset="normal",**key)["up"],2)
        self.assertEqual(one(pairs,metric="vis_alarm",subset="invisible",**key)["up"],0)
        ce = one(pairs,metric="ce",**key)
        w = s.fc.product_matrix([r["category"] for r in cohort])
        np.testing.assert_allclose([ce["lo"],ce["hi"]],s.fc.ci(w@x["ce"]))
        self.assertEqual(one(pairs,metric="auroc",arch="t320",contrast="soften_minus_new")["delta"],.5)
        x["vis_score"][0] = np.nan
        with self.assertRaisesRegex(ValueError,"metric"):
            s.paired(data,cohort)
        del data[s.KEYS[0]]
        with self.assertRaisesRegex(ValueError,"grid"):
            s.paired(data,cohort)


if __name__ == "__main__":
    unittest.main()
