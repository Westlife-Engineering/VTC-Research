"""Synthetic controls, dispatch isolation, and two-stage DScale4 comparisons."""
from contextlib import ExitStack, redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from lt import view_choice as vc
from lt.records import new

try:
    from test_scale_choice import fixture as scale_fixture, sources
except ModuleNotFoundError:
    from tests.test_scale_choice import fixture as scale_fixture, sources


def fixture():
    rows,w,data = scale_fixture()
    grid,controls = vc.sc.choose(data,w)
    refs = vc.weights_of(sources(data))
    scale = dict(grid=grid, decisions=controls, candidate_weights=[[*k,refs[k]] for k in sorted(refs)],
                 a6_choices="a"*64, **vc.sc.release(controls,refs))
    for k in vc.candidates():
        a,m,t = k
        if m == vc.BASE:
            continue
        d = {f:v.copy() for f,v in data[a,vc.BASE,384].items()}
        if m == "options" and a == "m512" and t in (480,672):
            d["ce"] *= .2
        if m == "route_plus" and t == 576:
            d["ce"] *= .75 if a == "m512" else .5
            d["singles"] *= 0
        if m == "route_minus" and t == 576:
            d["ce"] *= 1.5
        data[k] = d
    return rows,w,data,scale


def decisions(data,w):
    return vc.choose({k:data[k] for k in vc.candidates()},w)


class ViewChoice(unittest.TestCase):
    def test_grid_controls_and_release(self):
        _,w,data,scale = fixture()
        grid,selected = decisions(data,w)
        cells = vc.endpoints(selected,scale["decisions"])
        self.assertEqual((len(grid),len(data),len(selected)),(32,44,8))
        self.assertEqual(cells["t320","support2","chosen"],("t320","original",384))
        self.assertEqual(cells["m512","camera","chosen"],("m512","camera",480))
        self.assertEqual(cells["m512","options","chosen"],("m512","options",480))
        refs = vc.weights_of(sources(data))
        release = vc.release(selected,refs,scale)
        self.assertEqual(len(release["evaluations"]),17)
        self.assertEqual(len(release["required"]),32)
        self.assertTrue(all(k.startswith("DScale4-") for k in release["evaluations"]))
        self.assertEqual([k for k in release["required"] if k[2]==480],
                         [["m512","camera",480],["m512","options",480]])
        for k in vc.sc.candidates():
            with self.subTest(key=k), self.assertRaisesRegex(ValueError,"weights"):
                vc.release(selected,{**refs,k:"f"*64},scale)
        for wrong in (selected[:-1],selected[:-1]+[selected[0]],selected[:-1]+[dict(selected[-1],step=512)]):
            with self.assertRaises(ValueError):
                vc.endpoints(wrong,scale["decisions"])
        del data["t320","options",480]
        with self.assertRaises(ValueError):
            vc.choose({k:v for k,v in data.items() if k in vc.candidates()},w)

    def test_mean_and_interaction(self):
        rows,w,data,scale = fixture()
        _,selected = decisions(data,w)
        controls = scale["decisions"]
        with self.assertRaises(ValueError):
            vc.paired(data,rows,selected,controls,w)
        subset = {k:data[k] for k in vc.endpoints(selected,controls).values()}
        table = vc.paired(subset,rows,selected,controls,w)
        self.assertFalse(any(r["policy"]=="480" for r in table))
        def value(a,contrast="route_mean_minus_replay",metric="ce",policy="576"):
            item, = (r for r in table if r["arch"] == a and r["contrast"] == contrast
                     and r["metric"] == metric and r["policy"] == policy)
            return item
        for field in ("delta","lo","hi"):
            self.assertAlmostEqual(value("interaction")[field],-.125)
            self.assertAlmostEqual(value("m512")[field],.125)
            self.assertAlmostEqual(value("t320")[field],0.)
            self.assertAlmostEqual(value("m512","options_minus_camera",policy="chosen")[field],-.05)
            self.assertAlmostEqual(value("m512","route_mean_minus_new")[field],.625)
            self.assertAlmostEqual(value("m512",policy="chosen")[field],-.125)
        self.assertEqual(value("m512","route_plus_minus_replay","singles")["down"],48)
        self.assertIsNone(value("m512",metric="singles")["down"])
        self.assertIsNone(value("interaction",metric="singles")["down"])

    def test_realized_supervision(self):
        summary = dict(view_arm="support2",arch="m512",steps=288,full_steps=672,events=2304,
                       questions=6912,changed_queries=123)
        full = dict(events=5376,questions=16128,images=3072,objects=3072,qids=9216,semantic=9216,
                    route_views=5376,visual_inputs=5376,query_inputs=3195,refs=240,ref_objects=48,
                    input_trace="same")
        shared = {}
        def verify(item):
            vc.check_exposure("m512","support2",summary,dict(full_exposure=item),shared)
        verify(full)
        for change in (dict(semantic=16128),dict(visual_inputs=3072),dict(input_trace="drift"),
                       dict(query_inputs=5376),dict(images=5376),dict(refs=120)):
            with self.assertRaises(ValueError):
                verify(dict(full,**change))

    def test_frozen_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            (src/"lt").mkdir()
            hashes = {}
            for name in ("fit_probe","learn","host","routes","scale_probe","worker","view_probe",
                         "view_fork","view_diversity"):
                module = "lt/"+name+".py"
                (src/module).write_bytes(Path(vc.__file__).with_name(name+".py").read_bytes())
                hashes[module] = vc.digest(src/module)
            new(src/"sha256.json",hashes)
            c = dict(source_dir=str(src),env_hash="abc",dataset_revision="data",
                     model_revision="model",precision="bf16",attention="sdpa")
            locks = {}
            vc.source(c,locks)
            self.assertIn("check_lock",locks)
            with self.assertRaisesRegex(ValueError,"drift check_lock"):
                vc.source(c,dict(locks,check_lock="different"))
            (src/"lt/view_probe.py").write_text("changed")
            with self.assertRaisesRegex(ValueError,"changed source"):
                vc.source(c,locks)

    def test_dispatch_isolation(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(vc,"ROOT",Path(tmp)):
            folder = vc.ROOT/"provenance/src-synthetic"
            folder.mkdir(parents=True)
            label = "DScale4-select-options-m512-480"
            new(folder/"jobs.json",{"ok":label,"forbidden":"DScale3-recheck-replay-t320-672"})
            for name in ("ok","forbidden"):
                d = vc.ROOT/"runs"/name
                d.mkdir(parents=True)
                (d/"exit.json").write_text('{"status":"passed"}' if name=="ok" else "malformed")
            config = vc.ROOT/"runs/ok/config.json"
            new(config,dict(label=label,action="eval",fit_stage="select",panels=["a6_select"],
                            manifests={"a6_select.jsonl":"dummy"}))
            self.assertEqual(vc.jobs([label]),[vc.ROOT/"runs/ok"])
            config.unlink()
            new(config,dict(label=label,action="eval",fit_stage="recheck",panels=["a6_recheck"]))
            with self.assertRaisesRegex(ValueError,"dispatcher panel mismatch"):
                vc.jobs([label])

    def test_selection_control_provenance(self):
        rows,w,data,scale = fixture()
        scale["a6"] = "fixture"
        events = []
        def replay(d,stage,key,locks,choice,point):
            self.assertEqual(stage,"select")
            self.assertIsNone(choice)
            events.append(key)
            a,m,t = key
            panel = vc.vf.sf.PREFIX if m == vc.BASE else vc.rp.ANCHOR
            return {"a6_select":data[key],panel:data[key]},dict(label=d.name,arch=a,phase=m,step=t,
                       checkpoint_sha256=vc.fr.sha(list(key)),parent=vc.vf.st.ORIGINAL[a][0])
        def base(d,stage,a,m,t,locks,choice):
            return replay(d,stage,(a,m,t),locks,choice,None)
        def jobs(*names):
            self.assertTrue(all("-select-" in n for n in names))
            return [Path(n) for n in names]
        def read(file):
            return dict(seconds=1,items=96,predictions=288,wall_s=.9,peak_bytes=1,cache_hits=192,cache_writes=0)
        points = dict.fromkeys(data)
        with ExitStack() as stack,redirect_stdout(StringIO()):
            for obj,k,v in ((vc.sc,"new_run",replay),(vc,"new_run",replay),(vc.fr,"parse",base),
                            (vc.sc,"strata",lambda:(rows,[])),(vc.sc,"labels",jobs),
                            (vc.sc,"locked_a6",lambda p:{"evaluations":{
                             vc.fp.plan("recheck",a,vc.BASE,384)["label"]:vc.fr.sha([a,vc.BASE,384])
                             for a in vc.NETS}}),
                            (vc.sc,"exposure",lambda *args:[]),(vc.rg,"anchor",lambda *args:dict(n=192)),
                            (vc,"jobs",lambda names:jobs(*names)),(vc,"read",read)):
                stack.enter_context(patch.object(obj,k,v))
            _,prior,_,_ = vc.sc.collect(Path(scale["a6"]),points,{})
            scale["provenance"] = vc.fr.sha(prior)
            events.clear()
            obs,meta,_,_,cost = vc.collect(Path("mock"),scale,points,{})
            self.assertEqual(set(obs),set(data))
            self.assertEqual(len(events),44)
            self.assertEqual(sum(s["reused"] for s in meta),20)
            self.assertEqual(sum(s["reused"] for s in cost),20)
            scale["provenance"] = "changed"
            with self.assertRaisesRegex(ValueError,"changed DScale3 selection runs"):
                vc.collect(Path("mock"),scale,points,{})

    def test_two_stages(self):
        rows,w,data,scale = fixture()
        events = []
        def collect(scale_path,control,points,locks,choice=None):
            events.append("recheck" if choice else "select")
            result = data
            if choice:
                selection = vc.audit_receipt(choice,scale_path)
                result = {tuple(k):data[tuple(k)] for k in selection["required"]}
            return result,sources(result),[dict(n=192)],[dict(n=96)],[dict(n=1)]
        def run(out,choice=None):
            args = ["lt.view_choice","--scale",str(old),"--out",str(out)]
            if choice:
                args += ["--recheck",str(choice)]
            with patch.object(sys,"argv",args), redirect_stdout(StringIO()):
                vc.main()
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            scores = root/"scores"
            old = scores/"dscale3"/vc.sc.RECEIPT
            old.parent.mkdir(parents=True)
            new(old,scale)
            d = scores/"select"
            path = d/vc.RECEIPT
            for obj,k,v in ((vc,"ROOT",root),(vc.vp,"prereg",lambda:None),(vc,"controls",vc.read),
                            (vc.sc,"cohort",lambda stage:(rows,w)),(vc,"branches",lambda p,s:({},{})),
                            (vc,"collect",collect)):
                stack.enter_context(patch.object(obj,k,v))
            run(d)
            self.assertEqual(events,["select"])
            run(scores/"recheck",path)
            self.assertEqual(events,["select","select","recheck"])
            self.assertEqual(vc.read(scores/"recheck/summary.json")["choice"],vc.digest(path))
            data["t320","options",480]["ce"] *= 2
            with self.assertRaisesRegex(ValueError,"selection replay mismatch"):
                run(scores/"bad",path)
            data["t320","replay",480]["ce"] *= 2
            with self.assertRaisesRegex(ValueError,"changed DScale3 selection"):
                run(scores/"bad-control",path)
            self.assertEqual(events[-2:],["select","select"])
            c = vc.audit_receipt(path,old)
            c["evaluations"]["DScale4-recheck-options-t320-480"] = "a"*64
            path.unlink()
            new(path,c)
            with self.assertRaisesRegex(ValueError,"selection files"):
                vc.audit_receipt(path,old)
            summary = d/"summary.json"
            report = vc.read(summary)
            report["outputs"][path.name] = vc.digest(path)
            summary.unlink()
            new(summary,report)
            with self.assertRaisesRegex(ValueError,"unexpected recheck"):
                vc.audit_receipt(path,old)
