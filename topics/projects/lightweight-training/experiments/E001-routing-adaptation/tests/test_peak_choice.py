"""Synthetic A12 tests. No real registrations, score directories or predictions."""
from contextlib import ExitStack, redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from lt import peak_choice as pc
from lt.records import new
from test_gradient_choice import fixture as gradient_fixture


def fixture():
    rows,w,inputs,parts = gradient_fixture()
    data,terms = {},{}
    for k in pc.candidates():
        a,s,m,t = k
        # A7 chooses slow/192 and fast/384 respectively. A8 could have chosen
        # an excluded 288, leaving a missing central 96 in the new comparison.
        win = {("m512","constant"):("slow",192), ("t320","constant"):("fast",384),
               ("m512","warm_cosine"):("base",96), ("t320","warm_cosine"):("slow",192)}
        orig = a,"negative" if s == "warm_cosine" else "positive",96
        data[k] = {name:x.copy() for name,x in inputs[orig].items()}
        z = terms[k] = parts[orig].copy()
        if (m,t) != win[a,s]:
            z[:,[0,5,7]] += .5
            data[k]["ce"] += .5
            data[k]["vis_ce"] += 1.5
    return rows,w,data,terms


def metadata(k,stage,label):
    a,s,m,t = k
    return dict(label=label,run="run-"+label,parent="train-"+a+s+m,weights=pc.fr.sha(["model",*k]),
                checkpoint_sha256=pc.fr.sha(k),arch=a,step=t,stage=stage)


def archive(root,stack,data,w):
    paths = {study:root/"scores"/study/name for study,name in pc.PRIOR.items()}
    tables = {study:[] for study in paths}
    for k in pc.candidates():
        a,s,m,t = k
        study,label = pc.job("select",k,dict(A6={}))
        meta = metadata(k,"select",label)
        if study == "A6":
            tables["A6"].append(meta)
            tables["A7"].append(dict(meta,mode="base",reused=1))
            tables["A8"].append(dict(meta,mode="historic",reused=1))
        elif study != "A12":
            tables[study].append(dict(meta,mode=m if study=="A7" else s,reused=0))
    for study,p in paths.items():
        p.parent.mkdir(parents=True)
        pc.fc.save(p.parent,"sources",tables[study])
        if study != "A6":
            for name in pc.TABLES - {"sources.csv"}:
                (p.parent/name).write_text("synthetic")
    def save(study,**c):
        p = paths[study]
        version = pc.fp.VERSION if study=="A6" else pc.rp.VERSION
        new(p,dict(c,version=version))
        names = {"fit_probe","fit_choice","fit_read","rate_probe","rate_grid"}
        if study == "A8":
            names.add("schedule_choice")
        current = pc.modules()
        new(p.parent/"summary.json",dict(stage="select",choice=None,version=version,
            modules={m:current[m] for m in names},seed=pc.fc.SEED,draws=pc.fc.DRAWS,outputs={f.name:pc.digest(f) for f in p.parent.iterdir()}))
    needed = [pc.rg.old_key(a,t) for a in pc.NETS for t in (96,384)]
    save("A6",needed=needed,select=pc.fp.LOCK["a6_select"],recheck=pc.fp.LOCK["a6_recheck"],
         selection_sources=pc.fr.sha(tables["A6"]),
         evaluations={pc.fp.plan("recheck",a,m,t)["label"]:pc.fr.sha((a,"constant","base",t))
                      for a,m,t in needed})
    constant = {(a,m,t):data[a if a in pc.NETS else "m512","constant",m,t]
                for a in pc.fp.ARCHES for m,t in pc.OPTIONS}
    _,decisions,required = pc.rg.choose(constant,w)
    common = dict(a6_choices=pc.digest(paths["A6"]),panels=pc.fp.LOCK)
    save("A7",**common,decisions=decisions,required=required,preregistration=pc.rp.PLAN_SHA,
         provenance=pc.fr.sha(tables["A7"]),training_grid=pc.rp.TRAIN_SHA,
         selected_weights=[[a,m,t,pc.fr.sha((a,"constant",m,t))] for a,m,t in required if t],
         evaluations={pc.rp.plan("recheck",a,m,t)["label"]:pc.fr.sha((a,"constant",m,t))
                      for a,m,t in required if m!="base" or t==192})
    decisions = [dict(arch=a,method=m,schedule="warm_cosine" if m=="winner" else m,step=288,selected=1)
                 for a in pc.NETS for m in pc.sc.METHODS]
    required = sorted(set(pc.sc.endpoints(decisions).values()))
    save("A8",**common,decisions=decisions,required=required,preregistration=pc.rp.SCHEDULE_SHA,
         provenance=pc.fr.sha(tables["A8"]),
         selected_weights=[[a,s,t,pc.fr.sha((a,"constant" if s=="historic" else s,"base",t))]
                           for a,s,t in required],
         evaluations={pc.rp.plan("recheck",a,s,t)["label"]:pc.fr.sha((a,s,"base",t))
                      for a,s,t in required if s=="warm_cosine"})
    training = root/"synthetic-training.json"
    new(training,dict(runs={pc.gc.ng.BASE[a]:dict(saved={str(t):dict(
        weights=pc.fr.sha(["model",a,"constant","base",t]),file=pc.fr.sha([a,"constant","base",t]))
        for t in pc.STEPS}) for a in pc.NETS}))
    stack.enter_context(patch.object(pc.gc.ng,"TRAINING",training))
    stack.enter_context(patch.object(pc.gc.ng,"LOCK",pc.digest(training)))
    stack.enter_context(patch.object(pc.gc,"A6_SUMMARY",pc.digest(paths["A6"].parent/"summary.json")))
    stack.enter_context(patch.object(pc.gc.fn,"CHOICE",pc.digest(paths["A6"])))
    stack.enter_context(patch.object(pc.rp,"policy",lambda m:(pc.PRIOR["A7" if m=="slow" else "A8"],None)))
    for module in (pc,pc.gc):
        stack.enter_context(patch.object(module,"ROOT",root))
    return paths


class PeakChoice(unittest.TestCase):
    def test_tie_order(self):
        rows,w,data,_ = fixture()
        for arr in data.values():
            arr["ce"].fill(1.)
        _,selected = pc.choose(data,w[1:]/len(rows))
        self.assertEqual([(r["mode"],r["step"]) for r in selected],[("base",96)]*4)
        data["m512","constant","base",96]["ce"] += 1
        _,selected = pc.choose(data,w[1:]/len(rows))
        self.assertEqual(pc.key(selected[0]),("m512","constant","slow",96))
        data["m512","constant","slow",96]["ce"] += 1
        _,selected = pc.choose(data,w[1:]/len(rows))
        self.assertEqual(pc.key(selected[0]),("m512","constant","fast",96))
        with self.assertRaises(ValueError):
            pc.endpoints(selected[:-1]+[selected[0]])
        del data["m512","constant","fast",96]
        with self.assertRaisesRegex(ValueError,"incomplete"):
            pc.choose(data,w)

    def test_reuse(self):
        rows,w,data,_ = fixture()
        w = w[1:]/len(rows)
        grid,decisions = pc.choose(data,w)
        self.assertEqual((len(grid),len(decisions)),(36,4))
        refs = {k:pc.fr.sha(k) for k in data}
        with tempfile.TemporaryDirectory() as tmp,ExitStack() as stack:
            paths = archive(Path(tmp),stack,data,w)
            prior = pc.previous(paths)
            choice = pc.release(decisions,refs,prior)
            self.assertEqual(len(choice["required"]),15)
            self.assertEqual(len(choice["pending"]),9)
            self.assertIn(["m512","warm_cosine","base",96],choice["pending"])
            self.assertNotIn(["t320","constant","fast",384],choice["pending"])
            self.assertNotIn(["m512","constant","slow",192],choice["pending"])
            self.assertEqual(pc.pp.plan("recheck","m512","warm_cosine","base",96)["fit_owner"],
                             "A8-warm_cosine-m512")
            self.assertEqual({pc.pp.plan("recheck",*k)["label"]:refs[tuple(k)] for k in choice["pending"]},
                             choice["evaluations"])
            k = ("m512","warm_cosine","base",96)
            prior["A8"]["required"].append(["m512","warm_cosine",96])
            prior["A8"]["selected_weights"].append(["m512","warm_cosine",96,refs[k]])
            label = pc.rp.plan("recheck","m512","warm_cosine",96)["label"]
            prior["A8"]["evaluations"][label] = refs[k]
            self.assertNotIn(list(k),pc.release(decisions,refs,prior)["pending"])
            with self.assertRaisesRegex(ValueError,"weight mismatch"):
                pc.release(decisions,{**refs,k:"0"*64},prior)
            with self.assertRaisesRegex(ValueError,"nine-way"):
                pc.release([dict(decisions[0],ce=42.),*decisions[1:]],refs,prior)

    def test_paired(self):
        rows,w,data,parts = fixture()
        _,decisions = pc.choose(data,w[1:]/len(rows))
        y = np.asarray([r["visibility"] for r in rows])
        stats = {k:pc.estimates(y,data[k],parts[k],w) for k in set(pc.endpoints(decisions).values())}
        effects = list(pc.comparisons(stats,y,decisions))
        def find(a,m,s):
            row, = [r for r in effects if r["arch"]==a and r["metric"]==m and r["subset"]==s
                    and r["policy"]=="nine"]
            return row
        for field in ("delta","lo","hi"):
            self.assertAlmostEqual(find("m512","conditional_per_question","visible")[field],-3.)
            self.assertAlmostEqual(find("t320-m512","conditional_per_question","visible")[field],.5)
        r = find("m512","singles","visible")
        self.assertEqual((r["up"],r["down"],r["n"]),(1,4,8))
        self.assertIsNone(find("t320-m512","singles","visible")["up"])
        self.assertEqual({(r["constant"],r["warm_cosine"]) for r in effects if r["policy"]=="equal_sum"},
                         {("base","fast"),("slow","base")})
        self.assertAlmostEqual(find("m512","ce","all")["delta"],
            sum(find("m512",q+"_ce","all")["delta"] for q in pc.fp.SINGLES)/3)

    def test_two_stages(self):
        rows,w,data,parts = fixture()
        events = []
        def cohort(stage):
            events.append("rows-"+stage)
            return [dict(r,group_id=stage+r["group_id"]) for r in rows],w
        def replay(label,stage,k,locks,choice):
            label = label.name
            study,expected = pc.job(stage,k,prior)
            self.assertEqual(expected,label)
            receipt = paths.get(study,path) if stage == "recheck" else None
            self.assertEqual(choice,receipt)
            events.append(stage)
            return {pc.fp.HOLD[stage]:data[k]},metadata(k,stage,label)
        def parse(label,stage,a,m,t,locks,choice):
            return replay(label,stage,(a,"constant","base",t),locks,choice)
        def old(label,stage,a,m,t,locks,choice):
            k = (a,m,"base",t) if m=="warm_cosine" else (a,"constant",m,t)
            return replay(label,stage,k,locks,choice)
        def decompose(d,tag,rows,arr):
            k, = [k for k in data if data[k] is arr]
            return parts[k],dict(predictions=48,max_error=0.)
        def run(d,choice=None):
            args = ["lt.peak_choice","--a6",str(paths["A6"].parent),"--a7",str(paths["A7"]),
                    "--a8",str(paths["A8"]),"--out",str(d)]
            if choice:
                args += ["--recheck",str(choice)]
            with patch.object(sys,"argv",args),redirect_stdout(StringIO()):
                pc.main()
        with tempfile.TemporaryDirectory() as tmp,ExitStack() as stack:
            root = Path(tmp)
            paths = archive(root,stack,data,w[1:]/len(rows))
            prior = pc.previous(paths)
            for obj,name,value in ((pc.pp,"prereg",lambda:None),(pc.gc,"cohort",cohort),
                    (pc,"jobs",lambda names:list(map(Path,names))),(pc,"new_run",replay),(pc.fr,"parse",parse),
                    (pc.rg,"new_run",old),(pc.rg,"anchor",lambda *args:dict(n=192)),(pc.gc,"decompose",decompose)):
                stack.enter_context(patch.object(obj,name,value))
            d = root/"scores/select"
            path = d/pc.RECEIPT
            run(d)
            self.assertEqual(events,["rows-select"]+["select"]*36)
            chosen = pc.audit_receipt(path,paths)
            self.assertEqual(len(chosen["evaluations"]),9)
            run(root/"scores/recheck",path)
            self.assertEqual(events[37:],events[:37]+["rows-recheck"]+["recheck"]*15)
            data["t320","warm_cosine","base",192]["ce"] += .2
            with self.assertRaisesRegex(ValueError,"selection replay mismatch"):
                run(root/"scores/bad",path)
            self.assertEqual(events[-37:],events[:37])
            chosen["pending"].append(["m512","warm_cosine","slow",96])
            path.unlink()
            new(path,chosen)
            with self.assertRaisesRegex(ValueError,"selection files"):
                pc.audit_receipt(path)
            report = pc.read(d/"summary.json")
            report["outputs"][path.name] = pc.digest(path)
            (d/"summary.json").unlink()
            new(d/"summary.json",report)
            with self.assertRaisesRegex(ValueError,"wrong peak recheck"):
                pc.audit_receipt(path)
