"""Synthetic A12c replay. No registered predictions, GPU or data files."""
from contextlib import ExitStack, redirect_stdout
import csv
from io import StringIO
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from lt import peak_objective as po
from lt.records import new
from test_peak_choice import archive, fixture, metadata

pc = po.pc


def panel():
    y = np.array(["visible","normal","invisible","visible"]*2)
    w = pc.gc.recall.product_counts(np.repeat([0,1],4))
    obs = {}
    for k in po.KEYS:
        j = po.MODES.index(k[2])
        hits = np.array([[0,1,1,0,1,1,1,0], [1,0,0,1,0,0,0,1], [0,0,1,0,0,0,1,1]])[j]
        ce = np.array([[1,3],[3,2],[4,5]])[j]
        obs[k] = {("all","ce"):np.repeat(ce,4), ("visible","singles"):hits[y=="visible"],
                  ("all","singles"):hits, ("visible","conditional_per_question"):np.full(4,3-j),
                  ("visible","joint_strict"):hits[y=="visible"],
                  **{(v,"vis_alarm"):hits[y==v] for v in ("visible","normal","invisible")}}
    return obs,y,w,{k:pc.fr.sha(k) for k in po.KEYS}


class Objective(unittest.TestCase):
    def test_distinct_choices_paired_draws(self):
        obs,y,w,refs = panel()
        grid,rows = po.choose(obs,y,w,refs)
        self.assertEqual((len(grid),len(rows)),(48,16))
        self.assertEqual([r["mode"] for r in rows],["base","slow","base","fast"]*4)
        # Only samples consisting entirely of product 1 select slow by CE.
        p = float((w[1:,0]==0).mean())
        self.assertTrue(0 < p < 1)
        self.assertEqual(rows[0]["p_slow"],p)
        # Product 1 alone ties on visible hits and takes base, while CE takes slow.
        self.assertEqual(rows[1]["p_base"],p)
        self.assertEqual(rows[1]["match_frequency"],0.)
        self.assertEqual(rows[1]["n"],4)
        self.assertEqual(rows[2]["n"],8)

    def test_ties_and_missing(self):
        obs,y,w,refs = panel()
        for metrics in obs.values():
            for values in metrics.values():
                values.fill(1)
        _,rows = po.choose(obs,y,w,refs)
        self.assertEqual({(r["mode"],r["ties"],r["frequency"]) for r in rows},
                         {("base","base/slow/fast",1.)})
        obs[po.KEYS[0]]["all","ce"].fill(2)
        _,rows = po.choose(obs,y,w,refs)
        self.assertEqual((rows[0]["mode"],rows[0]["ties"]),("slow","slow/fast"))
        with self.assertRaisesRegex(ValueError,"terminal candidates"):
            po.choose({**obs,("m512","constant","base",96):{}},y,w,refs)
        with self.assertRaisesRegex(ValueError,"unpaired"):
            po.choose(obs,y,w[:-1],refs)

    def test_recovery_direction_and_intervals(self):
        obs,y,w,refs = panel()
        _,rows = po.choose(obs,y,w,refs)
        effects = list(po.effects(rows,obs,y,w))
        self.assertEqual(len(effects),96)
        def pick(rule,subset,metric):
            return next(r for r in effects if (r["rule"],r["subset"],r["metric"])==(rule,subset,metric))
        r = pick("visible","visible","singles")
        self.assertEqual((r["up"],r["down"],r["n"],r["delta"]),(3,1,4,.5))
        self.assertEqual((r["product_lo"],r["product_hi"]),(0.,1.))
        self.assertLess(r["lo"],0)
        self.assertEqual(pick("visible","normal","vis_alarm")["down"],2)
        self.assertIsNone(pick("visible","all","ce")["up"])
        for r in effects:
            if r["rule"]=="all":
                self.assertEqual([r[k] for k in ("delta","lo","hi","product_lo","product_hi")],[0]*5)
        with self.assertRaisesRegex(ValueError,"decision keys"):
            list(po.effects(rows[:-1]+[rows[0]],obs,y,w))

    def test_terminal_ce_agrees_with_screen_on_24_products(self):
        # Same panel size as the locked design. No original panel files are used.
        rng = np.random.default_rng(14)
        y = np.tile(["visible","normal","invisible","visible"],144)
        w = pc.gc.recall.product_counts(np.repeat(np.arange(24),24))
        data = {k:{"ce":rng.random(576)} for k in pc.candidates()}
        obs = {k:{("all","ce"):data[k]["ce"],("visible","singles"):rng.integers(2,size=288),
                  ("all","singles"):rng.integers(2,size=576),
                  ("visible","conditional_per_question"):rng.random(288)} for k in po.KEYS}
        _,rows = po.choose(obs,y,w,{k:pc.fr.sha(k) for k in po.KEYS})
        def keys(r):
            return r["arch"],r["schedule"],r["mode"],r["p_base"],r["p_slow"],r["p_fast"]
        self.assertEqual([keys(r) for r in rows if r["rule"]=="ce"],
                         [keys(r) for r in po.ps.choices(data,w) if r["rule"]=="full"])

    def test_object_sampling(self):
        _,y,_,_ = panel()
        w = po.objects(y)
        self.assertTrue(np.array_equal(w,po.objects(y)))
        for v in np.unique(y):
            mask = y==v
            self.assertTrue(np.all(w[:,mask].sum(1)==mask.sum()))
        with self.assertRaisesRegex(ValueError,"stratum"):
            po.objects(y[y!="normal"])

    def test_conditional_normalization(self):
        rows,_,arrays,terms = fixture()
        y = np.array([r["visibility"] for r in rows])
        data = {k:arrays[k] for k in po.KEYS}
        parts = {k:terms[k] for k in po.KEYS}
        obs = po.observations(y,data,parts)
        self.assertTrue(np.all(obs[po.KEYS[0]]["visible","conditional_per_question"]==5))
        parts[po.KEYS[0]][0,-1] += .01
        with self.assertRaisesRegex(ValueError,"CE identity"):
            po.observations(y,data,parts)

    def test_two_stages(self):
        # First create synthetic A12 receipts with its own CLI and prior-study readers.
        rows,_,data,parts = fixture()
        w = pc.gc.recall.product_counts([r["category"] for r in rows])
        events = []
        def cohort(stage):
            events.append("rows-"+stage)
            prefix = "select" if overlap else stage
            return [dict(r,group_id=prefix+r["group_id"]) for r in rows],w
        def replay(d,stage,k,locks,choice):
            study,label = pc.job(stage,k,prior)
            self.assertEqual(d.name,label)
            self.assertEqual(choice,paths.get(study,peak) if stage=="recheck" else None)
            events.append((stage,k[-1]))
            return {pc.fp.HOLD[stage]:data[k]},metadata(k,stage,label)
        def parse(d,stage,a,m,t,locks,choice):
            return replay(d,stage,(a,"constant","base",t),locks,choice)
        def old(d,stage,a,m,t,locks,choice):
            k = (a,m,"base",t) if m=="warm_cosine" else (a,"constant",m,t)
            return replay(d,stage,k,locks,choice)
        def decompose(d,tag,rows,arr):
            k, = [k for k in data if data[k] is arr]
            return parts[k],dict(predictions=48,max_error=0.)
        def run(module,d,*args):
            events.clear()
            argv = [module.__name__,"--out",str(d),*map(str,args)]
            with patch.object(sys,"argv",argv),redirect_stdout(StringIO()):
                module.main()
            return po.digest(d/"summary.json")
        with tempfile.TemporaryDirectory() as temp,ExitStack() as stack:
            root = Path(temp)
            paths = archive(root,stack,data,w[1:]/len(rows))
            prior = pc.previous(paths)
            overlap = False
            for obj,name,value in ((pc.pp,"prereg",lambda:None),(pc.gc,"cohort",cohort),
                    (pc,"jobs",lambda labels:list(map(Path,labels))),(pc,"new_run",replay),
                    (pc.fr,"parse",parse),(pc.rg,"new_run",old),(pc.rg,"anchor",lambda *args:dict(n=192)),
                    (pc.gc,"decompose",decompose),(po,"ROOT",root),(po.ps,"ROOT",root),(po,"EXP",root)):
                stack.enter_context(patch.object(obj,name,value))
            scores = root/"scores"
            plan = scores/"a12c-prereg"
            plan.mkdir()
            (root/"records").mkdir()
            (root/"records/PEAK-OBJECTIVE.md").write_text("one two")
            for name,value,field in (("PEAK-OBJECTIVE.md","one","PLAN"),("PRODUCT-CHECK.md"," two","SUPPLEMENT")):
                (plan/name).write_text(value)
                stack.enter_context(patch.object(po,field,po.digest(plan/name)))
            selection,check = scores/"select",scores/"recheck"
            peak = selection/pc.RECEIPT
            frozen,output = scores/"a12c-select",scores/"a12c-recheck"
            primary = ["--a6",paths["A6"].parent,"--a7",paths["A7"],"--a8",paths["A8"]]
            select_sha = run(pc,selection,*primary)
            stage1 = ["--select",selection,"--select-sha",select_sha]
            frozen_sha = run(po,frozen,*stage1)
            expected = ["rows-select"]+[("select",384)]*12
            self.assertEqual(events,expected)
            with self.assertRaisesRegex(ValueError,"incomplete second stage"):
                run(po,output,*stage1,"--recheck",check)
            self.assertEqual(events,[])
            check_sha = run(pc,check,*primary,"--recheck",peak)
            stage2 = [*stage1,"--frozen",frozen,"--frozen-sha",frozen_sha,
                      "--recheck",check,"--recheck-sha",check_sha]
            run(po,output,*stage2)
            self.assertEqual(events,expected+["rows-recheck"]+[("recheck",384)]*12)
            with (output/"effects.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),96)
            bad = scores/"a12c-bad"
            overlap = True
            with self.assertRaisesRegex(ValueError,"overlap"):
                run(po,bad,*stage2)
            self.assertEqual(events,expected+["rows-recheck"])
            overlap = False
            # A corrupted freeze must stop before even opening a missing recheck receipt.
            (frozen/"choices.csv").write_text("tampered")
            with self.assertRaisesRegex(ValueError,"changed tables"):
                run(po,bad,*stage2[:-3],scores/"missing","--recheck-sha",check_sha)
            self.assertEqual(events,expected)
            # A self-consistently rehashed, altered table must also be rejected.
            report = po.read(frozen/"summary.json")
            report["outputs"]["choices.csv"] = po.digest(frozen/"choices.csv")
            changed = frozen/"summary.json"
            changed.unlink()
            new(changed,report)
            stage2[stage2.index("--frozen-sha")+1] = po.digest(changed)
            with self.assertRaisesRegex(ValueError,"changed table choices"):
                run(po,bad,*stage2[:-3],scores/"missing","--recheck-sha",check_sha)
            self.assertEqual(events,expected)
            with self.assertRaisesRegex(ValueError,"wrong stage"):
                run(po,bad,"--select",check,"--select-sha",check_sha)
            self.assertEqual(events,[])
            self.assertFalse(bad.exists())
