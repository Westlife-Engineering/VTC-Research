"""Synthetic DScale7 controls, exposure, interactions and selection replay."""
from contextlib import ExitStack, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from lt import axis_choice as ac
from lt.records import new

try:
    from test_scale_choice import fixture as scale_fixture, sources
except ModuleNotFoundError:
    from tests.test_scale_choice import fixture as scale_fixture, sources


def fixture():
    rows,w,data = scale_fixture()
    grid,controls = ac.sc.choose(data,w)
    refs = ac.weights_of(sources(data))
    scale = dict(grid=grid, decisions=controls, candidate_weights=[[*k,refs[k]] for k in sorted(refs)],
                 a6_choices="a"*64, **ac.sc.release(controls,refs))
    visible = np.array([r["visibility"]=="visible" for r in rows])
    for k in ac.candidates():
        a,m,t = k
        if m == ac.BASE:
            continue
        d = {f:v.copy() for f,v in data[a,ac.BASE,384].items()}
        if m == "reword" and a == "m512" and t in (480,672):
            d["ce"] *= .25
        if t == 576:
            d["loc_ce"][~visible] = 10 if m=="factored" else 1
            d["loc_ce"][visible] = dict(coarse_first=.5,coarse_last=.75,reword=1.25,
                                        factored=.625 if a=="m512" else 1.5)[m]
            if m == "factored":
                d["loc_hit"][1:10:4] = 0
                d["vis_alarm"][::4] = 0
            elif m == "reword":
                d["loc_hit"][3:10:4] = 0
        data[k] = d
    return rows,w,data,scale


def decisions(data,w):
    return ac.choose({k:data[k] for k in ac.candidates()},w)


def branch(a,m,axis=True):
    name = f"DScale7-{m}-{a}" if axis else f"DScale3-{m}-{a}"
    summary = dict(label=name,arch=a,steps=288,full_steps=672,events=2304,questions=6912,
                   nonzero_lr=288,measured_changes=288,full_nonzero_lr=672,step_s=1,optimizer_s=2,
                   wall_s=3,gpu_s=5)
    prefix = dict(parent=ac.TRAIN.st.ORIGINAL[a][0],checkpoint=ac.fr.sha([a,ac.BASE,384]),weights="model")
    evidence = dict(prefix=prefix,segments=[dict(gpu_s=2),dict(gpu_s=3)],
                    checkpoints={t:dict(candidate=True,file=ac.fr.sha([a,m,t])) for t in ac.STEPS[1:]})
    if axis:
        n = 2304 if m in ("coarse_first","coarse_last") else 4608
        semantic = n if m != "reword" else 0
        summary.update(axis_arm=m,changed_prompts=n,changed_semantics=semantic)
        full = dict(events=5376,questions=16128,images=3072,objects=3072,refs=120,ref_objects=24,
                    qids=9216+n,semantic=9216+semantic,route_views=3072,visual_inputs=3072,query_inputs=3072,
                    image_prompts=9216+n,input_trace="trace-"+m,stems=5,prompts=50)
        evidence.update(full_exposure=full,manifest=ac.TRAIN.sf.SUFFIX[ac.TRAIN.PANEL])
    return summary,evidence


class AxisChoice(unittest.TestCase):
    def test_grid_controls_and_release(self):
        _,w,data,scale = fixture()
        grid,selected = decisions(data,w)
        cells = ac.endpoints(selected,scale["decisions"])
        self.assertEqual((len(grid),len(data),len(selected)),(32,44,8))
        # The best visible localization point must never choose the checkpoint.
        self.assertEqual(cells["m512","factored","chosen"],("m512","original",384))
        self.assertEqual(cells["m512","camera","chosen"],("m512","camera",480))
        self.assertEqual(cells["m512","reword","chosen"],("m512","reword",480))
        refs = ac.weights_of(sources(data))
        release = ac.release(selected,refs,scale)
        self.assertEqual(len(release["evaluations"]),17)
        self.assertEqual(len(release["required"]),32)
        self.assertTrue(all(k.startswith("DScale7-recheck-") for k in release["evaluations"]))
        self.assertEqual([k for k in release["required"] if k[2]==480],
                         [["m512","camera",480],["m512","reword",480]])
        for k in ac.sc.candidates():
            with self.subTest(key=k), self.assertRaisesRegex(ValueError,"weights"):
                ac.release(selected,{**refs,k:"f"*64},scale)
        with self.assertRaises(ValueError):
            ac.endpoints(selected[:-1]+[selected[0]],scale["decisions"])
        del data["t320","factored",480]
        with self.assertRaises(ValueError):
            ac.choose({k:v for k,v in data.items() if k in ac.candidates()},w)

    def test_primary_interactions_and_transitions(self):
        rows,w,data,scale = fixture()
        _,selected = decisions(data,w)
        controls = scale["decisions"]
        with self.assertRaises(ValueError):
            ac.paired(data,rows,selected,controls,w)
        subset = {k:data[k] for k in ac.endpoints(selected,controls).values()}
        table = ac.paired(subset,rows,selected,controls,w)
        self.assertFalse(any(r["policy"]=="480" for r in table))
        def value(a,contrast=ac.PRIMARY,metric="loc_ce",part="visible",policy="576"):
            item, = (r for r in table if r["arch"] == a and r["contrast"] == contrast
                     and r["metric"] == metric and r["policy"] == policy and r["subset"] == part)
            return item
        self.assertEqual(table[:3],[value(a) for a in (*ac.NETS,"interaction")])
        for f in ("delta","lo","hi"):
            self.assertAlmostEqual(value("m512")[f],-.625)
            self.assertAlmostEqual(value("t320")[f],.25)
            self.assertAlmostEqual(value("interaction")[f],.875)
            self.assertAlmostEqual(value("m512",ac.JOINT)[f],.375)
            self.assertAlmostEqual(value("t320",ac.JOINT)[f],1.25)
            self.assertAlmostEqual(value("m512",ac.JOINT,policy="chosen")[f],0)
            self.assertAlmostEqual(value("m512","reword_minus_camera","ce","all","chosen")[f],0)
        self.assertEqual(value("m512")["n"],48)
        self.assertGreater(value("m512",part="all")["delta"],0)
        self.assertEqual(value("m512",metric="loc_hit")["up"],2)
        self.assertEqual(value("m512",metric="loc_hit")["down"],3)
        self.assertEqual(json.loads(value("m512",metric="loc_hit")["up_indices"]),[3,7])
        self.assertEqual(json.loads(value("m512",metric="loc_hit")["down_indices"]),[1,5,9])
        self.assertEqual(value("m512",metric="vis_alarm",part="normal")["down"],24)
        self.assertIsNone(value("m512")["up"])
        self.assertIsNone(value("m512",ac.JOINT,"loc_hit")["up"])
        self.assertIsNone(value("interaction",metric="loc_hit")["down"])
        line = ac.metric_line(rows,data["m512","factored",576],"select")
        self.assertEqual(line["visible_loc_ce"],.625)

    def test_product_pairing(self):
        rows,w,data,scale = fixture()
        w = ac.fc.product_matrix([row["category"] for row in rows])
        _,selected = decisions(data,w)
        subset = {k:data[k] for k in ac.endpoints(selected,scale["decisions"]).values()}
        d = subset["m512","factored",576]["loc_ce"]
        d[:] = np.arange(len(rows))//4
        primary = ac.paired(subset,rows,selected,scale["decisions"],w)[0]
        draws = np.random.default_rng(20261228).multinomial(24,np.full(24,1/24),size=2000)
        expected = draws@(np.arange(24)-1.25)/24
        self.assertEqual(primary["draws"],2000)
        self.assertAlmostEqual(primary["delta"],10.25)
        np.testing.assert_allclose([primary["lo"],primary["hi"]],np.quantile(expected,[.025,.975]))

    def test_branch_audit(self):
        *_,scale = fixture()
        old = {}
        for a in ac.NETS:
            for m in ac.sc.MODES:
                s,e = branch(a,m,False)
                old[s["label"]] = dict(summary=s,evidence=e)
        history = {}
        for a in ac.NETS:
            for m in ac.ARMS:
                s,e = branch(a,m)
                history[s["label"]] = s,e
        with tempfile.TemporaryDirectory() as tmp,redirect_stdout(StringIO()), \
             patch.object(ac,"jobs",lambda x:x),patch.object(ac.TRAIN,"audit",history.__getitem__):
            path = Path(tmp)/ac.sc.RECEIPT
            new(path.parent/"branches.json",old)
            audits,points = ac.branches(path,scale)
            self.assertEqual((len(audits),len(points)),(14,42))
            s,e = history["DScale7-reword-t320"]
            full = e["full_exposure"]
            for source,key,newval in ((full,"semantic",13824),(full,"qids",9216),
                                      (full,"visual_inputs",5376),(full,"input_trace","changed"),
                                      (s,"measured_changes",280),(s,"gpu_s",7),
                                      (e["prefix"],"checkpoint","wrong"),(e["prefix"],"weights","wrong")):
                original = source[key]
                source[key] = newval
                with self.subTest(key=key),self.assertRaises(ValueError):
                    ac.branches(path,scale)
                source[key] = original

    def test_source_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            (src/"lt").mkdir()
            hashes = {}
            for name in ("fit_probe","learn","host","routes","scale_probe","worker",*ac.SOURCE_FILES):
                file = "lt/"+name+".py"
                (src/file).write_bytes(Path(ac.__file__).with_name(name+".py").read_bytes())
                hashes[file] = ac.digest(src/file)
            new(src/"sha256.json",hashes)
            c = dict(source_dir=str(src),env_hash="abc",dataset_revision="data",
                     model_revision="model",precision="bf16",attention="sdpa")
            locks = {}
            ac.source(c,locks)
            self.assertIn("check_lock",locks)
            (src/"lt/axis_questions.py").write_text("changed")
            with self.assertRaisesRegex(ValueError,"changed source"):
                ac.source(c,locks)

    def test_selection_before_recheck(self):
        rows,w,data,scale = fixture()
        seen = []
        def meta(stage,k):
            a,m,t = k
            probe = ac.shared.fp if m == ac.BASE else ac.PROBE if m in ac.ARMS else ac.shared.sp
            return dict(label=probe.plan(stage,*k)["label"],stage=stage,arch=a,phase=m,step=t,
                        parent=ac.TRAIN.st.ORIGINAL[a][0],checkpoint_sha256=ac.fr.sha(list(k)))
        scale["a6"] = "mock_a6"
        scale["provenance"] = ac.fr.sha([dict(meta("select",k),mode=k[1],reused=int(k[1]==ac.BASE))
                                         for k in sorted(ac.sc.candidates(),key=lambda k:k[1]!=ac.BASE)])
        def replay(d,stage,k,locks,choice,point):
            seen.append((stage,k))
            self.assertEqual(d.name,meta(stage,k)["label"])
            self.assertEqual(choice is not None,stage=="recheck")
            if choice:
                self.assertEqual(choice,path if k[1] in ac.ARMS else
                                 Path("mock_a6/choices.json") if k[1]==ac.BASE else old)
            return {ac.shared.fp.HOLD[stage]:data[k],ac.shared.rp.ANCHOR:data[k],
                    ac.TRAIN.sf.PREFIX:data[k]},meta(stage,k)
        def base(d,stage,a,m,t,locks,choice):
            return replay(d,stage,(a,m,t),locks,choice,None)
        def run(out,choice=None):
            args = ["lt.axis_choice","--scale",str(old),"--out",str(out)]
            if choice:
                args += ["--recheck",str(choice)]
            with patch.object(sys,"argv",args),redirect_stdout(StringIO()):
                ac.main()
        with tempfile.TemporaryDirectory() as tmp,ExitStack() as stack:
            root = Path(tmp)
            scores = root/"scores"
            old = scores/"dscale3"/ac.sc.RECEIPT
            old.parent.mkdir(parents=True)
            new(old,scale)
            d = scores/"select"
            path = d/ac.RECEIPT
            index = root/"provenance/src-synthetic"
            index.mkdir(parents=True)
            jobs = {}
            for stage in ("select","recheck"):
                for key in data:
                    label = meta(stage,key)["label"]
                    jobs[label] = label
                    job = root/"runs"/label
                    job.mkdir(parents=True)
                    panel = ac.shared.fp.HOLD[stage]
                    new(job/"config.json",dict(label=label,action="eval",fit_stage=stage,panels=[panel],
                                               manifests={panel+".jsonl":"synthetic"}))
                    new(job/"result.json",dict(items=96,predictions=288,wall_s=1,peak_bytes=1,
                                               cache_hits=192,cache_writes=0))
                    if stage=="select":
                        new(job/"exit.json",dict(status="passed",seconds=2))
                    else:
                        (job/"exit.json").write_text("must not open yet")
            new(index/"jobs.json",jobs)
            for obj,key,v in ((ac,"ROOT",root),(ac.shared,"ROOT",root),(ac.PROBE,"prereg",lambda:None),
                              (ac,"controls",ac.shared.read),(ac.sc,"cohort",lambda stage:(rows,w)),
                              (ac,"branches",lambda p,s:({},dict.fromkeys(data))),
                              (ac.sc,"new_run",replay),(ac,"new_run",replay),(ac.fr,"parse",base),
                              (ac.sc,"strata",lambda:(rows,[])),(ac.sc,"exposure",lambda *args:[dict(paired=1,revisit="none")]),
                              (ac.shared.rg,"anchor",lambda *args:dict(n=192))):
                stack.enter_context(patch.object(obj,key,v))
            run(d)
            self.assertEqual(len(seen),44)
            receipt = ac.audit_receipt(path,old)
            self.assertEqual(set(receipt["evaluations"]),{meta("recheck",tuple(k))["label"]
                             for k in receipt["required"] if k[1] in ac.ARMS})
            for mode,error in (("factored","selection replay mismatch"),("replay","changed DScale3 selection")):
                field = data["t320",mode,480]["ce"]
                field *= 2
                with self.assertRaisesRegex(ValueError,error):
                    run(scores/("bad-"+mode),path)
                field /= 2
            self.assertEqual({s for s,k in seen},{"select"})
            for k in receipt["required"]:
                file = root/"runs"/meta("recheck",tuple(k))["label"]/"exit.json"
                file.unlink()
                new(file,dict(status="passed",seconds=2))
            seen.clear()
            run(scores/"recheck",path)
            self.assertEqual([s for s,k in seen],["select"]*44+["recheck"]*32)
            self.assertEqual(ac.shared.read(scores/"recheck/summary.json")["choice"],ac.digest(path))
            # Even updating the summary checksum cannot release another 480-step point.
            receipt["evaluations"]["DScale7-recheck-factored-t320-480"] = "a"*64
            path.unlink()
            new(path,receipt)
            with self.assertRaisesRegex(ValueError,"selection files"):
                ac.audit_receipt(path,old)
            summary = d/"summary.json"
            report = ac.shared.read(summary)
            report["outputs"][path.name] = ac.digest(path)
            summary.unlink()
            new(summary,report)
            with self.assertRaisesRegex(ValueError,"unexpected recheck"):
                ac.audit_receipt(path,old)
