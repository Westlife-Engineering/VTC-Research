"""DScale9 synthetic tables and release tests. No dispatcher, reserved panels, or GPU."""
from contextlib import ExitStack, redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from lt import balance_choice as bc
from lt.records import new


def fixture():
    rows = [dict(visibility=("normal","visible","invisible","visible")[i%4],category=i//4) for i in range(96)]
    weights = bc.fc.product_matrix([r["category"] for r in rows])
    visible = np.array([r["visibility"] == "visible" for r in rows])
    data = {}
    for a,m,t in bc.candidates():
        item = {k:np.ones(96) for k in ("ce","vis_ce","type_ce","loc_ce","brier","hit","confidence","invalid",
                "menu_hit","vis_alarm","vis_score","vis_hit","type_hit","loc_hit","type_strict",
                "loc_strict","singles","joint_strict")}
        if m == "matched" and t == 672:
            item["ce"] *= .5 if a == "m512" else .75
            item["singles"][1::4] = 0
            item["vis_score"] = visible.astype(float)
        if m == "random" and t == 672:
            item["singles"][3::4] = 0
        data[a,m,t] = item
    data["m512","random",480]["ce"] *= .25
    data["m512","random",576]["ce"] *= .25
    data["t320","matched",576]["ce"] *= .125
    return rows,weights,data


def source(k,stage):
    a,m,t = k
    label = (bc.fp if m == bc.BASE else bc.PROBE).plan(stage,*k)["label"]
    parent = bc.TRAIN.st.ORIGINAL[a][0] if m == bc.BASE else f"DScale9-{m}-{a}"
    return dict(label=label,run=label+"-run",parent=parent,checkpoint_sha256=bc.fr.sha(k),
                weights=bc.fr.sha(["model",*k]),config="config",evidence="evidence",source_hash="source",
                stage=stage,arch=a,phase=m,step=t)


def historical(d):
    keys = [(a,bc.BASE,384) for a in bc.NETS]
    rows = [source(k,"select") for k in keys]
    bc.fc.save(d,"sources",rows)
    new(d/"choices.json",dict(version=bc.fp.VERSION,selection_sources=bc.fr.sha(rows),needed=keys,
        evaluations={source(k,"recheck")["label"]:bc.fr.sha(k) for k in keys},
        select=bc.fp.LOCK["a6_select"],recheck=bc.fp.LOCK["a6_recheck"]))
    new(d/"summary.json",dict(version=bc.fp.VERSION,stage="select",outputs={f.name:bc.digest(f) for f in d.iterdir()}))


MANIFESTS = {panel:bc.fr.sha(panel) for panel in bc.TRAIN.PANELS}


def synthetic_train(name):
    _,m,a = name.split("-")
    panel = f"balance_{m}_2304"
    summary = dict(label=name,arch=a,panel=panel,steps=288,full_steps=672,events=2304,questions=6912)
    exposure = dict(events=5376,questions=16128,objects=4754,images=4754,route_views=4754,
                    semantic=14262,refs=120,ref_objects=24,input_trace=m)
    def point(mode,t):
        s = source((a,mode,t),"select")
        return dict(run=s["parent"],file=s["checkpoint_sha256"],model=s["weights"],candidate=True)
    base = point(bc.BASE,384)
    prefix = dict(parent=base["run"],checkpoint=base["file"],weights=base["model"],
                  evidence_sha256=bc.TRAIN.st.ORIGINAL[a][1])
    evidence = dict(prefix=prefix,manifest=MANIFESTS[panel],identity=dict(receipt=bc.PROBE.BALANCE_SHA),
                    checkpoints={t:point(m,t) for t in bc.STEPS[1:]},full_exposure=exposure,
                    prefixes={t:dict(events=t*8) for t in bc.STEPS[1:]})
    return summary,evidence,[dict(seconds=1.)]*672,None,None


class BalanceChoice(unittest.TestCase):
    def test_wrong_ancestor_blocks_selection(self):
        with patch.object(bc,"jobs",lambda names:names), patch.object(bc.TRAIN,"audit",synthetic_train), \
             patch.object(bc.PROBE,"prereg",return_value=MANIFESTS):
            key = bc.fp.plan("recheck","m512",bc.BASE,384)["label"]
            with self.assertRaisesRegex(ValueError,"different A6 ancestor"):
                bc.branches(dict(evaluations={key:"wrong"}))

    def test_grid_and_release(self):
        _,w,data = fixture()
        grid,decisions = bc.choose(data,w)
        cells = bc.endpoints(decisions)
        self.assertEqual((len(grid),len(data),len(decisions)),(16,14,4))
        self.assertEqual(cells["t320","random","chosen"],("t320","original",384))
        self.assertEqual(cells["m512","random","chosen"],("m512","random",480))
        r = bc.release(decisions,{k:bc.fr.sha(k) for k in data})
        self.assertEqual((len(r["required"]),len(r["evaluations"])),(8,6))
        self.assertEqual([k for k in r["required"] if k[2] == 480],[["m512","random",480]])
        self.assertEqual([k for k in r["required"] if k[2] == 576],[["t320","matched",576]])
        self.assertTrue(all("384" not in name for name in r["evaluations"]))
        for a in bc.NETS:
            for m in bc.MODES:
                self.assertIn([a,m,672],r["required"])
        for wrong in (decisions[1:],decisions[:-1]+[decisions[0]],decisions[:-1]+[dict(decisions[-1],step=512)]):
            with self.assertRaises(ValueError):
                bc.endpoints(wrong)
        del data["t320","random",480]
        with self.assertRaises(ValueError):
            bc.choose(data,w)

    def test_primary_interactions_and_binary_changes(self):
        rows,w,data = fixture()
        _,decisions = bc.choose(data,w)
        with self.assertRaises(ValueError):
            bc.paired(data,rows,decisions,w)
        subset = {k:data[k] for k in bc.endpoints(decisions).values()}
        table = bc.paired(subset,rows,decisions,w)
        self.assertEqual({r["policy"] for r in table},{"672","chosen"})
        def value(a,contrast="matched_minus_random",metric="ce",policy="672"):
            item, = (r for r in table if r["arch"] == a and r["contrast"] == contrast
                     and r["metric"] == metric and r["policy"] == policy)
            return item
        for field in ("delta","lo","hi"):
            self.assertAlmostEqual(value("interaction")[field],.25)
            self.assertAlmostEqual(value("m512")[field],-.5)
            self.assertAlmostEqual(value("m512","random_minus_original",policy="chosen")[field],-.75)
            self.assertAlmostEqual(value("m512",metric="auroc")[field],.5)
        s = value("m512",metric="singles")
        self.assertEqual((s["n"],s["draws"],s["up"],s["down"]),(48,2000,24,24))
        self.assertIsNone(value("interaction",metric="singles")["down"])

    def test_frozen_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            (src/"lt").mkdir()
            hashes = {}
            for name in ("fit_probe","learn","host","routes","scale_probe","worker",*bc.SOURCE_FILES):
                module = "lt/"+name+".py"
                (src/module).write_bytes(Path(bc.__file__).with_name(name+".py").read_bytes())
                hashes[module] = bc.digest(src/module)
            new(src/"sha256.json",hashes)
            c = dict(source_dir=str(src),env_hash="env",dataset_revision="data",model_revision="model",
                     precision="bf16",attention="sdpa")
            locks = {}
            bc.source(c,locks)
            self.assertTrue({"check_lock","evaluate","task_ce"} <= set(locks))
            with self.assertRaisesRegex(ValueError,"drift task_ce"):
                bc.source(c,dict(locks,task_ce="different"))
            (src/"lt/balance_probe.py").write_text("changed")
            with self.assertRaisesRegex(ValueError,"changed source"):
                bc.source(c,locks)

    def test_two_stages_and_tampering(self):
        rows,w,data = fixture()
        events = []
        def collect(a6,points,locks,choice=None):
            stage = "recheck" if choice else "select"
            events.append(stage)
            keys = [tuple(k) for k in bc.audit_receipt(choice,a6)["required"]] if choice else bc.candidates()
            sources = [dict(source(k,stage),mode=k[1],reused=int(k[1] == bc.BASE)) for k in keys]
            return {k:data[k] for k in keys},sources,[dict(n=192)],[dict(items=576)]
        def run(out,choice=None):
            args = ["lt.balance_choice","--a6",str(a6),"--out",str(out)]
            if choice:
                args += ["--recheck",str(choice)]
            with patch.object(sys,"argv",args), redirect_stdout(StringIO()):
                bc.main()
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            scores = root/"scores"
            a6 = scores/"a6"
            a6.mkdir(parents=True)
            historical(a6)
            d = scores/"select"
            path = d/bc.RECEIPT
            for obj,k,v in ((bc,"ROOT",root),(bc.sc,"ROOT",root),(bc.PROBE,"prereg",lambda:MANIFESTS),
                            (bc,"cohort",lambda stage:(rows,w)),(bc,"jobs",lambda names:names),
                            (bc.TRAIN,"audit",synthetic_train),
                            (bc,"collect",collect)):
                stack.enter_context(patch.object(obj,k,v))
            run(d)
            self.assertEqual(events,["select"])
            run(scores/"recheck",path)
            self.assertEqual(events,["select","select","recheck"])
            self.assertEqual(bc.read(scores/"recheck/summary.json")["choice"],bc.digest(path))
            self.assertFalse((scores/"recheck/training.csv").exists())
            data["t320","random",480]["ce"] *= 2
            with self.assertRaisesRegex(ValueError,"selection replay mismatch"):
                run(scores/"bad",path)
            self.assertEqual(events[-1],"select")
            c = bc.audit_receipt(path,a6)
            c["evaluations"]["DScale9-recheck-random-t320-480"] = "a"*64
            path.unlink()
            new(path,c)
            with self.assertRaisesRegex(ValueError,"selection files"):
                bc.audit_receipt(path,a6)
            summary = d/"summary.json"
            report = bc.read(summary)
            report["outputs"][path.name] = bc.digest(path)
            summary.unlink()
            new(summary,report)
            with self.assertRaisesRegex(ValueError,"unexpected recheck"):
                bc.audit_receipt(path,a6)

    def test_collection_uses_original_first_and_never_rereads_anchor_at_recheck(self):
        rows,w,data = fixture()
        _,decisions = bc.choose(data,w)
        receipt = bc.release(decisions,{k:bc.fr.sha(k) for k in data})
        points = {}
        calls = []
        for k in data:
            s = source(k,"select")
            points[k] = dict(run=s["parent"],file=s["checkpoint_sha256"],model=s["weights"])
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack, redirect_stdout(StringIO()):
            root = Path(tmp)
            historical(root)
            choice = root/bc.RECEIPT
            def jobs(names):
                dirs = []
                for label in names:
                    d = root/label
                    if not d.exists():
                        d.mkdir()
                        new(d/"exit.json",dict(seconds=2.))
                        new(d/"result.json",dict(items=576,predictions=1728,wall_s=1.,peak_bytes=1,
                                                 cache_hits=1152,cache_writes=0))
                    dirs.append(d)
                return dirs
            def parse(d,stage,a,m,t,locks,path):
                self.assertEqual(m,bc.BASE)
                self.assertEqual(t,384)
                self.assertEqual(path,root/"choices.json" if stage == "recheck" else None)
                calls.append((stage,m))
                locks[a] = True
                return {bc.fp.HOLD[stage]:data[a,m,t]},source((a,m,t),stage)
            def parse_new(d,stage,k,locks,path,point):
                self.assertEqual(set(locks),set(bc.NETS))
                self.assertEqual(path,choice if stage == "recheck" else None)
                calls.append((stage,k[1]))
                return {bc.fp.HOLD[stage]:data[k]},source(k,stage)
            for obj,k,v in ((bc.fr,"parse",parse),(bc,"jobs",jobs),(bc,"new_run",parse_new),
                            (bc.rg,"anchor",lambda arrays,*key:dict(n=192)),
                            (bc,"audit_receipt",lambda p,d:receipt)):
                stack.enter_context(patch.object(obj,k,v))
            self.assertEqual(len(bc.collect(root,points,{})[2]),14)
            self.assertEqual(calls[:2],[("select",bc.BASE)]*2)
            self.assertTrue(all(stage == "select" for stage,_ in calls))
            result,_,anchor,_ = bc.collect(root,points,{},choice)
            self.assertFalse(anchor)
            self.assertEqual(set(result),set(bc.endpoints(decisions).values()))
            points["m512",bc.BASE,384]["model"] = "other"
            with self.assertRaisesRegex(ValueError,"A6 original evaluation"):
                bc.collect(root,points,{})
