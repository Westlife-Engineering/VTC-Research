"""DScale5 selection, endpoint gating, paired products and frozen caches on synthetic rows."""
from contextlib import ExitStack, redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from lt import large_choice as lc
from lt.records import new

try:
    from test_scale_choice import fixture as scale_fixture, sources
except ModuleNotFoundError:
    from tests.test_scale_choice import fixture as scale_fixture, sources


def fixture():
    rows,w,controls = scale_fixture()
    grid,decisions = lc.sc.choose(controls,w)
    refs = lc.weights_of(sources(controls))
    scale = dict(grid=grid,candidate_weights=[[*k,refs[k]] for k in sorted(refs)],
                 **lc.sc.release(decisions,refs))
    data = {}
    for k in lc.candidates():
        a,m,t = k
        d = {f:v.copy() for f,v in controls[a,"new",672].items()}
        if m == "camera" and a == "m512" and t in (768,864):
            d["ce"] *= .125
        if m == "newnormal" and t == 1056:
            d["ce"] *= .75 if a == "m512" else .5
            d["singles"] *= 0
        data[k] = d
    return rows,w,data,scale


class LargeChoice(unittest.TestCase):
    def test_grid_and_release(self):
        _,w,data,scale = fixture()
        grid,selected = lc.choose(data,w)
        cells = lc.endpoints(selected)
        self.assertEqual((len(grid),len(data),len(selected)),(36,32,6))
        self.assertEqual(cells["t320","camera","chosen"],("t320","new",672))
        self.assertEqual(cells["m512","camera","chosen"],("m512","camera",768))
        self.assertEqual(cells["m512","newnormal","chosen"],("m512","newnormal",1056))
        refs = lc.weights_of(sources(data))
        release = lc.release(selected,refs,scale)
        self.assertEqual(len(release["evaluations"]),13)
        self.assertEqual(len(release["required"]),15)
        self.assertTrue(all(k.startswith("DScale5-") for k in release["evaluations"]))
        self.assertEqual([k for k in release["required"] if k[2] not in (672,1056,1152)],
                         [["m512","camera",768]])
        for a in lc.NETS:
            with self.assertRaisesRegex(ValueError,"control weights"):
                lc.release(selected,{**refs,(a,"new",672):"f"*64},scale)
        for wrong in (selected[:-1],selected[:-1]+[selected[0]],selected[:-1]+[dict(selected[-1],step=384)]):
            with self.assertRaises(ValueError):
                lc.endpoints(wrong)
        del data["t320","newnormal",864]
        with self.assertRaises(ValueError):
            lc.choose(data,w)

    def test_interaction_and_strata(self):
        rows,w,data,_ = fixture()
        _,selected = lc.choose(data,w)
        with self.assertRaises(ValueError):
            lc.paired(data,rows,selected,w)
        subset = {k:data[k] for k in lc.endpoints(selected).values()}
        table = lc.paired(subset,rows,selected,w)
        self.assertEqual({r["policy"] for r in table},{"1056","1152","chosen"})
        def value(a,metric="ce",policy="1056",subset="all"):
            item, = (r for r in table if r["arch"] == a and r["contrast"] == "newnormal_minus_camera"
                     and r["metric"] == metric and r["policy"] == policy and r["subset"] == subset)
            return item
        for field in ("delta","lo","hi"):
            self.assertAlmostEqual(value("interaction")[field],-.25)
            self.assertAlmostEqual(value("m512")[field],-.25)
            self.assertAlmostEqual(value("t320",subset="normal")[field],-.5)
            self.assertAlmostEqual(value("m512",policy="chosen")[field],.625)
            self.assertAlmostEqual(value("interaction",metric="auroc")[field],0.)
        self.assertEqual(value("m512","singles",subset="visible")["down"],48)
        self.assertIsNone(value("m512",subset="invisible")["down"])
        self.assertIsNone(value("interaction","singles",subset="visible")["down"])

    def test_product_auc(self):
        rows = [dict(category=j, visibility="visible" if i%2 else "normal")
                for j in range(4) for i in range(2+j)]
        products = np.array([r["category"] for r in rows])
        pos = np.array([r["visibility"]=="visible" for r in rows])
        scores = np.arange(len(rows))%3
        w = lc.fc.product_matrix(products,draws=20)
        values = lc.auc_draws(rows,scores,w)
        for v,weight in zip(values,np.vstack([np.ones(len(rows)),w]),strict=True):
            p,n = scores[pos,None],scores[~pos]
            pairs = weight[pos,None]*weight[~pos]
            self.assertAlmostEqual(v,float((((p>n)+.5*(p==n))*pairs).sum()/pairs.sum()))

    def test_dispatch_and_cache(self):
        rows,w,data,scale = fixture()
        meta = [dict(s,label=f"DScale3-select-new-{s['arch']}-672",reused=0)
                for s in sources(data) if s["step"] == 672]
        scale["provenance"] = lc.fr.sha(meta)
        def replay(d,stage,key,locks,choice,point):
            self.assertEqual(stage,"select")
            self.assertIsNone(choice)
            record = dict(sources([key])[0],label=d.name)
            return {"a6_select":data[key]},record
        def jobs(names):
            self.assertEqual(len(names),32)
            self.assertTrue(all("-select-" in n for n in names))
            self.assertEqual({n for n in names if n.startswith("DScale3")},{r["label"] for r in meta})
            return [Path(n) for n in names]
        def read(file):
            return dict(seconds=1,items=96,predictions=288,wall_s=.9,peak_bytes=1,cache_hits=192,cache_writes=0)
        def manifest(panel):
            return rows,lc.rp.ANCHOR_SHA if panel == lc.rp.ANCHOR else lc.fp.DATA["warm"][1]
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack, redirect_stdout(StringIO()):
            path = Path(tmp)/lc.sc.RECEIPT
            lc.fc.save(path.parent,"sources",meta)
            for obj,k,v in ((lc,"jobs",jobs),(lc,"parse",replay),(lc,"read",read),
                            (lc.fr,"manifest",manifest),(lc.rg,"anchor",lambda *args:dict(n=192))):
                stack.enter_context(patch.object(obj,k,v))
            obs,src,_,cost = lc.collect(path,scale,dict.fromkeys(data),{})
            self.assertEqual(set(obs),set(data))
            self.assertEqual(sum(s["reused"] for s in src),2)
            self.assertEqual(sum(s["reused"] for s in cost),2)
            data["m512","new",672]["ce"] *= 2
            with self.assertRaisesRegex(ValueError,"cache drift"):
                lc.collect(path,scale,dict.fromkeys(data),{})
            scale["provenance"] = "changed"
            with self.assertRaisesRegex(ValueError,"selection provenance"):
                lc.collect(path,scale,dict.fromkeys(data),{})

    def test_frozen_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            (src/"lt").mkdir()
            hashes = {}
            for name in ("fit_probe","learn","host","routes","scale_probe","worker","large_probe","large_fork"):
                module = "lt/"+name+".py"
                (src/module).write_bytes(Path(lc.__file__).with_name(name+".py").read_bytes())
                hashes[module] = lc.digest(src/module)
            new(src/"sha256.json",hashes)
            c = dict(source_dir=str(src),env_hash="abc",dataset_revision="data",
                     model_revision="model",precision="bf16",attention="sdpa")
            locks = {}
            lc.source(c,locks)
            self.assertIn("check_lock",locks)
            with self.assertRaisesRegex(ValueError,"drift check_lock"):
                lc.source(c,dict(locks,check_lock="different"))
            (src/"lt/large_probe.py").write_text("changed")
            with self.assertRaisesRegex(ValueError,"changed source"):
                lc.source(c,locks)

    def test_two_stages(self):
        rows,w,data,scale = fixture()
        events = []
        def collect(scale_path,control,points,locks,choice=None):
            events.append("recheck" if choice else "select")
            result = data
            if choice:
                selection = lc.audit_receipt(choice,scale_path)
                result = {tuple(k):data[tuple(k)] for k in selection["required"]}
            return result,sources(result),[dict(n=192)],[dict(n=1)]
        def run(out,choice=None):
            args = ["lt.large_choice","--scale",str(old),"--out",str(out)]
            if choice:
                args += ["--recheck",str(choice)]
            with patch.object(sys,"argv",args), redirect_stdout(StringIO()):
                lc.main()
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            scores = root/"scores"
            old = scores/"dscale3"/lc.sc.RECEIPT
            old.parent.mkdir(parents=True)
            new(old,scale)
            d = scores/"select"
            path = d/lc.RECEIPT
            for obj,k,v in ((lc,"ROOT",root),(lc.lp,"prereg",lambda:None),(lc.sc,"audit_receipt",lc.read),
                            (lc.sc,"cohort",lambda stage:(rows,w)),(lc,"branches",lambda p,s:({},{},[dict(n=1)])),
                            (lc,"collect",collect)):
                stack.enter_context(patch.object(obj,k,v))
            run(d)
            self.assertEqual(events,["select"])
            run(scores/"recheck",path)
            self.assertEqual(events,["select","select","recheck"])
            self.assertEqual(lc.read(scores/"recheck/summary.json")["choice"],lc.digest(path))
            data["t320","replay",864]["ce"] *= 2
            with self.assertRaisesRegex(ValueError,"selection replay mismatch"):
                run(scores/"bad",path)
            self.assertEqual(events[-1],"select")
            c = lc.audit_receipt(path,old)
            c["evaluations"]["DScale5-recheck-camera-t320-768"] = "a"*64
            path.unlink()
            new(path,c)
            with self.assertRaisesRegex(ValueError,"selection files"):
                lc.audit_receipt(path,old)
            summary = d/"summary.json"
            report = lc.read(summary)
            report["outputs"][path.name] = lc.digest(path)
            summary.unlink()
            new(summary,report)
            with self.assertRaisesRegex(ValueError,"unexpected recheck"):
                lc.audit_receipt(path,old)

    def test_full_size_bootstrap(self):
        rows,_,data,_ = fixture()
        w = lc.fc.product_matrix([r["category"] for r in rows]*6)
        self.assertEqual(w.shape,(2000,576))
        full = {k:{f:np.tile(v,6) for f,v in arr.items()} for k,arr in data.items()}
        _,decisions = lc.choose(full,w)
        table = lc.paired(full,rows*6,decisions,w,selection=True)
        self.assertEqual(len(table),21*17*6)
        self.assertTrue(all(r["draws"]==2000 and r["lo"]<=r["hi"] for r in table))
        self.assertEqual({r["n"] for r in table},{144,288,576})

    def test_training_segments(self):
        _,_,data,scale = fixture()
        refs = lc.weights_of(sources(data))
        def point(a,m,t):
            return dict(candidate=True,file=refs[a,m,t],model=a,run=a if m=="new" else
                        "first" if t<=864 else "last")
        prior = {f"DScale3-new-{a}":dict(summary=dict(full_step_s=672),
                    evidence=dict(checkpoints={"672":point(a,"new",672)},full_exposure={"events":5376}))
                 for a in lc.NETS}
        def audit(name):
            _,m,a = name.split("-")
            summary = dict(label=name,arch=a,steps=480,full_steps=1152,events=3840,questions=11520,
                           measured_changes=480,nonzero_lr=480,full_nonzero_lr=1152)
            evidence = dict(prefix=dict(parent=a,weights=a,checkpoint=refs[a,"new",672],actual=dict(events=5376)),
                            segments=[dict(run="first",first=673,last=875),dict(run="last",first=876,last=1152)],
                            checkpoints={t:point(a,m,t) for t in lc.STEPS[1:]},
                            prefixes={t:dict(input_trace=m) for t in lc.STEPS[1:]})
            return summary,evidence,[dict(seconds=1)]*1152
        with patch.object(lc,"read",return_value=prior),patch.object(lc,"jobs",lambda names:names), \
             patch.object(lc.lf,"audit",audit), redirect_stdout(StringIO()):
            _,points,exposure = lc.branches(Path("synthetic"),scale)
            self.assertEqual(set(points),set(data))
            self.assertEqual(len(exposure),32)
            self.assertTrue(all(r["added_step_s"]==r["step"]-672 for r in exposure))
            prior["DScale3-new-m512"]["evidence"]["checkpoints"]["672"]["model"] = "wrong"
            with self.assertRaisesRegex(ValueError,"weights"):
                lc.branches(Path("synthetic"),scale)
