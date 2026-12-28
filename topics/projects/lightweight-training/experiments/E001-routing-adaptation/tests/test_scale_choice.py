"""DScale3 controls, signed contrasts, two-stage replay and tamper tests on synthetic rows."""
from contextlib import ExitStack, redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from lt import scale_choice as sc
from lt.records import new


def fixture():
    rows = [dict(visibility=("normal","visible","invisible","visible")[i%4],category=i//4) for i in range(96)]
    w = sc.fc.product_matrix([r["category"] for r in rows],draws=48)
    data = {}
    for k in sc.candidates():
        a,m,t = k
        z = np.ones(96)
        d = {field:z.copy() for field in ("ce","type_ce","loc_ce","vis_ce","brier","confidence","hit",
             "invalid","menu_hit","singles","type_hit","loc_hit","type_strict","loc_strict","joint_strict",
             "vis_alarm","vis_score")}
        if m == "new" and t == 576:
            d["ce"] *= .5 if a == "m512" else .75
            d["singles"] *= 0
        data[k] = d
    data["m512","camera",480]["ce"] *= .25
    data["m512","camera",672]["ce"] *= .25
    return rows,w,data


def sources(data):
    return [dict(arch=a,mode=m,step=t,checkpoint_sha256=sc.fr.sha([a,m,t])) for a,m,t in data]


class ScaleChoice(unittest.TestCase):
    def test_grid_and_release(self):
        _,w,data = fixture()
        grid,decisions = sc.choose(data,w)
        cells = sc.endpoints(decisions)
        self.assertEqual(len(grid),24)
        self.assertEqual(len(data),20)
        self.assertEqual(len(decisions),6)
        self.assertEqual(cells["t320","replay","chosen"],("t320","original",384))
        self.assertEqual(cells["m512","camera","chosen"],("m512","camera",480))
        refs = sc.weights_of(sources(data))
        r = sc.release(decisions,refs)
        self.assertEqual(len(r["evaluations"]),13)
        self.assertEqual(len(r["required"]),15)
        self.assertEqual([k for k in r["required"] if k[2] == 480],[["m512","camera",480]])
        for a in sc.NETS:
            for m in sc.MODES:
                for t in (576,672):
                    self.assertIn([a,m,t],r["required"])
        for wrong in (decisions[1:],decisions[:-1]+[decisions[0]],
                      decisions[:-1]+[dict(decisions[-1],step=512)]):
            with self.assertRaises(ValueError):
                sc.endpoints(wrong)
        del data["t320","replay",480]
        with self.assertRaises(ValueError):
            sc.choose(data,w)

    def test_interaction(self):
        rows,w,data = fixture()
        _,decisions = sc.choose(data,w)
        with self.assertRaises(ValueError):
            sc.paired(data,rows,decisions,w)
        subset = {k:data[k] for k in sc.endpoints(decisions).values()}
        table = sc.paired(subset,rows,decisions,w)
        self.assertFalse(any(r["policy"] == "480" for r in table))
        def value(a,contrast="new_minus_replay",metric="ce",policy="576"):
            item, = (r for r in table if r["arch"] == a and r["contrast"] == contrast
                     and r["metric"] == metric and r["policy"] == policy)
            return item
        for field in ("delta","lo","hi"):
            self.assertAlmostEqual(value("interaction")[field],.25)
            self.assertAlmostEqual(value("m512")[field],-.5)
            self.assertAlmostEqual(value("m512","camera_minus_original",policy="chosen")[field],-.75)
            self.assertAlmostEqual(value("interaction","new_minus_camera",policy="chosen")[field],-.5)
        self.assertEqual(value("m512",metric="singles")["down"],48)
        self.assertIsNone(value("interaction",metric="singles")["down"])

    def test_repeated_groups(self):
        rows,_,data = fixture()
        for i,r in enumerate(rows):
            r["group_id"] = i
        groups = list(range(48))+[-1]*720+list(range(48,96))
        for m in sc.MODES:
            key = ("m512",m,480)
            items = list(sc.exposure(rows,groups,key,data[key]))
            self.assertEqual([r["n"] for r in items],[48,48])
            self.assertEqual([r["revisit"] for r in items],[m if m != "new" else "none","none"])
        key = ("m512","original",384)
        original = list(sc.exposure(rows,groups,key,data[key]))
        self.assertEqual([r["cutoff"] for r in original],[480,480,576,672])
        self.assertEqual({r["revisit"] for r in original},{"none"})

    def test_two_stages(self):
        rows,w,data = fixture()
        events = []
        def collect(a6,points,locks,choice=None):
            events.append("recheck" if choice else "select")
            if choice:
                selection = sc.audit_receipt(choice,a6)
                result = {tuple(k):data[tuple(k)] for k in selection["required"]}
                return result,sources(result),[],[]
            return data,sources(data),[dict(n=192)],[dict(n=96)]
        def run(out,choice=None):
            args = ["lt.scale_choice","--a6",str(a6),"--out",str(out)]
            if choice:
                args += ["--recheck",str(choice)]
            with patch.object(sys,"argv",args), redirect_stdout(StringIO()):
                sc.main()
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            scores = root/"scores"
            a6 = scores/"a6"
            a6.mkdir(parents=True)
            new(a6/"choices.json",{})
            d = scores/"select"
            path = d/sc.RECEIPT
            for obj,k,v in ((sc,"ROOT",root),(sc.sp,"prereg",lambda:None),(sc,"locked_a6",lambda p:None),
                            (sc,"cohort",lambda stage:(rows,w)),(sc,"branches",lambda:({},{})),(sc,"collect",collect)):
                stack.enter_context(patch.object(obj,k,v))
            run(d)
            self.assertEqual(events,["select"])
            run(scores/"recheck",path)
            self.assertEqual(events,["select","select","recheck"])
            report = sc.read(scores/"recheck/summary.json")
            self.assertEqual(report["choice"],sc.digest(path))
            # Change an unselected point while leaving the original choices intact.
            data["t320","replay",480]["ce"] *= 2
            with self.assertRaisesRegex(ValueError,"selection replay mismatch"):
                run(scores/"bad",path)
            self.assertEqual(events[-1],"select")
            c = sc.audit_receipt(path,a6)
            c["evaluations"]["DScale3-recheck-replay-t320-480"] = "a"*64
            path.unlink()
            new(path,c)
            with self.assertRaisesRegex(ValueError,"selection files"):
                sc.audit_receipt(path,a6)
            summary = d/"summary.json"
            report = sc.read(summary)
            report["outputs"][path.name] = sc.digest(path)
            summary.unlink()
            new(summary,report)
            with self.assertRaisesRegex(ValueError,"unexpected recheck"):
                sc.audit_receipt(path,a6)

    def test_missing_ancestor(self):
        with tempfile.TemporaryDirectory() as tmp:
            a6 = Path(tmp)/"scores/a6"
            with patch.object(sc,"ROOT",Path(tmp)),patch.object(sc.rg,"load_a6",return_value={"needed":[]}):
                with self.assertRaisesRegex(ValueError,"original step 384"):
                    sc.locked_a6(a6)

    def test_frozen_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            (src/"lt").mkdir()
            hashes = {}
            for name in ("fit_probe","learn","host","routes","scale_probe","worker"):
                module = "lt/"+name+".py"
                (src/module).write_bytes(Path(sc.__file__).with_name(name+".py").read_bytes())
                hashes[module] = sc.digest(src/module)
            new(src/"sha256.json",hashes)
            c = dict(source_dir=str(src),env_hash="abc",dataset_revision="data",
                     model_revision="model",precision="bf16",attention="sdpa")
            locks = {}
            sc.source(c,locks)
            self.assertIn("evaluate",locks)
            self.assertIn("task_ce",locks)
            with self.assertRaisesRegex(ValueError,"drift task_ce"):
                sc.source(c,dict(locks,task_ce="different"))
            (src/"lt/host.py").write_text("changed")
            with self.assertRaisesRegex(ValueError,"changed source"):
                sc.source(c,locks)
