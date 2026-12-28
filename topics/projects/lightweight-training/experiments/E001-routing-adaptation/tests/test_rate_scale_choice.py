"""DScale8. Entire synthetic A6/A7 ancestry, selection replay and paired estimates."""
from contextlib import ExitStack, redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from lt import rate_scale_choice as sc
from lt.records import new


def rows(n,stage):
    return [dict(group_id=f"{stage}-{i}", visibility=("normal","visible","invisible","visible")[i%4],
                 category=i%24 if stage == "train" else i//(n//24)) for i in range(n)]


def arrays(n):
    return {f:np.ones(n) for f in ("ce","type_ce","loc_ce","vis_ce","brier","confidence","hit",
            "invalid","menu_hit","singles","type_hit","loc_hit","type_strict","loc_strict","joint_strict",
            "vis_alarm","vis_score")}


def fixture(n=96):
    data = {k:arrays(n) for k in sc.candidates()}
    for a,m,t,x in (("m128","new",480,.25), ("m128","new",576,.5), ("m128","new",672,.25),
                    ("m512","new",576,.6), ("m512","replay",576,.9), ("t320","new",672,.3)):
        data[a,m,t]["ce"] *= x
    data["m128","new",576]["singles"] *= 0
    return data


def weight(*k):
    return sc.fr.sha(k)


class RateScaleChoice(unittest.TestCase):
    def test_grid(self):
        w = sc.fc.product_matrix([r["category"] for r in rows(96,"select")],draws=64)
        data = fixture()
        grid,decisions = sc.choose(data,w)
        self.assertEqual((len(data),len(grid),len(decisions)),(28,32,8))
        cells = sc.endpoints(decisions)
        self.assertEqual(cells["m128","new","chosen"],("m128","new",480))
        self.assertEqual(cells["m1536","new","chosen"],("m1536",sc.BASE,384))
        self.assertEqual(cells["t320","new","chosen"],("t320","new",672))
        release = sc.release(decisions,{k:weight(*k) for k in data})
        self.assertEqual(len(release["required"]),14)
        self.assertEqual(len(release["evaluations"]),10)
        self.assertEqual([k for k in release["required"] if k[2] == 672],[["t320","new",672]])
        for a in sc.NETS:
            for m in sc.MODES:
                self.assertIn([a,m,576],release["required"])
                self.assertNotIn(f"DScale8-recheck-{m}-{a}-384",release["evaluations"])
        for bad in (decisions[:-1],decisions[:-1]+[decisions[0]],decisions[:-1]+[dict(decisions[-1],step=512)]):
            with self.assertRaises(ValueError):
                sc.endpoints(bad)
        del data["m512","replay",480]
        with self.assertRaisesRegex(ValueError,"incomplete"):
            sc.choose(data,w)

    def test_paired(self):
        batch = rows(96,"recheck")
        w = sc.fc.product_matrix([r["category"] for r in batch],draws=64)
        data = fixture()
        _,decisions = sc.choose(data,w)
        with self.assertRaisesRegex(ValueError,"unexpected"):
            sc.paired(data,batch,decisions,w)
        used = {v:data[v] for v in sc.endpoints(decisions).values()}
        table = sc.paired(used,batch,decisions,w)
        self.assertEqual({r["policy"] for r in table},{"576","chosen"})
        def result(contrast="new_minus_replay",policy="576",metric="ce",subset="all"):
            x, = (r for r in table if r["arch"] == "m128" and r["contrast"] == contrast
                  and r["metric"] == metric and r["subset"] == subset and r["policy"] == policy)
            return x
        for field in ("delta","lo","hi"):
            self.assertAlmostEqual(result()[field],-.5)
            self.assertAlmostEqual(result("interaction_new_minus_replay")[field],-.2)
            self.assertAlmostEqual(result("interaction_new_minus_replay","chosen")[field],-.45)
            self.assertAlmostEqual(result("new_minus_original","chosen")[field],-.75)
        self.assertEqual(result(metric="singles",subset="visible")["down"],48)
        self.assertIsNone(result("interaction_new_minus_replay",metric="singles")["down"])
        # A shared product perturbation must cancel on each individual draw.
        for a in ("m512","m128"):
            data[a,"new",576]["ce"] += np.repeat(np.arange(24),4)
        table = sc.paired(used,batch,decisions,w)
        self.assertLess(result()["lo"],result()["hi"])
        self.assertAlmostEqual(result("interaction_new_minus_replay")["lo"],-.2)
        self.assertAlmostEqual(result("interaction_new_minus_replay")["hi"],-.2)

    def test_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            (src/"lt").mkdir()
            hashes = {}
            for name in ("fit_probe","learn","host","routes","scale_probe","worker",*sc.SOURCE_FILES):
                module = "lt/"+name+".py"
                (src/module).write_bytes(Path(sc.__file__).with_name(name+".py").read_bytes())
                hashes[module] = sc.digest(src/module)
            new(src/"sha256.json",hashes)
            c = dict(source_dir=str(src),env_hash="env",dataset_revision="data",model_revision="model",
                     precision="bf16",attention="sdpa")
            locks = {}
            sc.source(c,locks)
            for field in ("check_lock","task_ce","evaluate"):
                with self.assertRaisesRegex(ValueError,"drift "+field):
                    sc.source(c,dict(locks,**{field:"changed"}))
            (src/"lt/rate_scale_probe.py").write_text("changed")
            with self.assertRaisesRegex(ValueError,"changed source"):
                sc.source(c,locks)


class RateScaleReplay(unittest.TestCase):
    """Read synthetic receipts with the real reducer. Fake only the registered runs and manifests."""
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = self.root = Path(tmp.name)
        self.scores = root/"scores"
        self.a6,self.a7 = (self.scores/s for s in ("a6","a7"))
        self.a6.mkdir(parents=True)
        self.a7.mkdir()
        self.events = []
        self.data = fixture(576)
        self.weights = {a:weight(a,sc.BASE,384) for a in sc.NETS}
        self.controls()
        receipt = self.a7/"rate_choices.json"
        for obj,k,v in ((sc,"ROOT",root),(sc.PROBE,"prereg",lambda:None),(sc.sf,"CHOICE",receipt),
                        (sc.sf,"CHOICE_SHA",sc.digest(receipt)),(sc.sf,"selected",lambda:self.weights),
                        (sc,"jobs",self.jobs),(sc.sf,"audit",self.audit),(sc.fr,"manifest",self.manifest),
                        (sc.fr,"parse",self.reuse),(sc.rg,"new_run",self.reuse),(sc,"new_run",self.fresh)):
            stack.enter_context(patch.object(obj,k,v))

    def meta(self,stage,key):
        a,m,t = key
        old = m == sc.BASE
        label = (sc.baseline(stage,a) if old else sc.PROBE.plan(stage,*key))["label"]
        parent = sc.sf.ORIGINAL[a][0] if old else f"DScale8-{m}-{a}"
        phase = sc.RATE_MODE[a] if old and a != "m1536" else m
        return dict(label=label,run=label,parent=parent,checkpoint_sha256=weight(*key),weights="weights",
                    stage=stage,arch=a,phase=phase,step=t)

    def controls(self):
        new(self.a6/"choices.json",dict(select=sc.fp.LOCK["a6_select"],recheck=sc.fp.LOCK["a6_recheck"],
            needed=[["m1536","original",384]],evaluations={sc.baseline("recheck","m1536")["label"]:
                                                           self.weights["m1536"]}))
        a6sha = sc.digest(self.a6/"choices.json")
        new(self.a6/"summary.json",dict(stage="select",version=sc.fp.VERSION,outputs={"choices.json":a6sha}))
        sources,decisions,refs,todo,keys = [],[],[],{},set()
        for a,m in sc.RATE_MODE.items():
            sources.append(dict(self.meta("select",(a,sc.BASE,384)),mode=m,reused=int(m=="base")))
            keys.update((a,mode,t) for mode,t in sc.rg.ANCHORS)
            for policy,mode in (("three","base"),("nine",m)):
                keys.add((a,mode,384))
                decisions.append(dict(arch=a,mode=mode,policy=policy,step=384,lr=sc.rp.RATES[mode],selection_ce=1.))
            refs.append([a,m,384,self.weights[a]])
            if m != "base":
                todo[sc.baseline("recheck",a)["label"]] = self.weights[a]
        sc.fc.save(self.a7,"sources",sources)
        new(self.a7/"rate_choices.json",dict(a6_choices=a6sha,version=sc.rp.VERSION,preregistration=sc.rp.PLAN_SHA,
            training_grid=sc.rp.TRAIN_SHA,panels=sc.fp.LOCK,required=sorted(keys),evaluations=todo,decisions=decisions,
            provenance=sc.fr.sha(sources),selected_weights=refs))
        new(self.a7/"summary.json",dict(stage="select",version=sc.rp.VERSION,
            outputs={f.name:sc.digest(f) for f in self.a7.iterdir()}))

    def jobs(self,names):
        if names[0].split("-")[1] in sc.fp.HOLD:
            stage = names[0].split("-")[1]
            self.events.append(stage)
            self.assertTrue(all(f"-{stage}-" in n for n in names))
            self.assertEqual(names[0],sc.baseline(stage,"m1536")["label"])
        paths = [self.root/"runs"/n for n in names]
        for d in paths:
            if not d.exists():
                d.mkdir(parents=True)
                new(d/"result.json",dict(items=576,predictions=1728,wall_s=1.,peak_bytes=2,cache_hits=3,cache_writes=0))
                new(d/"exit.json",dict(seconds=2.))
        return paths

    def audit(self,d):
        _,m,a = d.name.split("-")
        panel = f"scale_{m}_2304"
        saves = {t:dict(run=d.name,file=weight(a,m,t),candidate=True,model="weights") for t in sc.STEPS[1:]}
        return (dict(label=d.name,panel=panel,arch=a,lr=sc.sf.RATES[a],steps=288,measured_changes=288,
                     full_steps=672,events=2304,questions=6912),
                dict(manifest=sc.sf.SUFFIX[panel],checkpoints=saves,segments=[dict(run=d.name,first=385,last=672)],
                     prefixes={t:dict(input_trace=m) for t in saves},full_exposure=dict(refs=120,ref_objects=24),
                     prefix=dict(parent=sc.sf.ORIGINAL[a][0],checkpoint=self.weights[a],step=384,weights="weights")))

    def manifest(self,panel):
        if panel in sc.fp.LOCK:
            return rows(576,panel),sc.fp.LOCK[panel]
        if panel == sc.rp.ANCHOR:
            return rows(192,"train"),sc.rp.ANCHOR_SHA
        if panel == "scale_replay_2304":
            return rows(2304,"train"),sc.sf.SUFFIX[panel]
        n,h = sc.fp.DATA[panel]
        return rows(n,"train"),h

    def fake(self,d,stage,key):
        a,m,t = key
        result = {sc.fp.HOLD[stage]:self.data[key]}
        if stage == "select":
            name = "a2_original_3072" if m == sc.BASE and a == "m1536" else sc.rp.ANCHOR
            result[name] = arrays(192)
        meta = self.meta(stage,key)
        self.assertEqual(d.name,meta["label"])
        return result,meta

    def reuse(self,d,stage,a,mode,t,locks,path):
        self.assertEqual(mode,sc.BASE if a == "m1536" else "fast")
        self.assertEqual(path,None if stage == "select" else
                         self.a6/"choices.json" if a == "m1536" else self.a7/"rate_choices.json")
        return self.fake(d,stage,(a,sc.BASE,t))

    def fresh(self,d,stage,key,locks,path,point):
        self.assertEqual(point["file"],weight(*key))
        self.assertEqual(path is None,stage == "select")
        return self.fake(d,stage,key)

    def score(self,name,receipt=None):
        out = self.scores/name
        args = ["lt.rate_scale_choice","--a6",str(self.a6),"--out",str(out)]
        if receipt:
            args += ["--recheck",str(receipt)]
        with patch.object(sys,"argv",args), redirect_stdout(StringIO()):
            sc.main()
        return out

    def test_two_stages(self):
        selected = self.score("select")
        path = selected/sc.RECEIPT
        self.assertEqual(self.events,["select"])
        self.assertEqual(sc.read(selected/"summary.json")["selected_steps"],{"384":4,"480":1,"576":2,"672":1})
        result = self.score("recheck",path)
        self.assertEqual(self.events,["select","select","recheck"])
        self.assertEqual(sc.read(result/"summary.json")["choice"],sc.digest(path))
        self.data["m128","replay",480]["ce"] *= 2
        with self.assertRaisesRegex(ValueError,"selection replay mismatch"):
            self.score("bad",path)
        self.assertEqual(self.events[-1],"select")
        c = sc.audit_receipt(path,self.a6)
        c["evaluations"]["DScale8-recheck-new-m128-672"] = "a"*64
        path.unlink()
        new(path,c)
        with self.assertRaisesRegex(ValueError,"selection files"):
            sc.audit_receipt(path)
        p = selected/"summary.json"
        report = sc.read(p)
        report["outputs"][path.name] = sc.digest(path)
        p.unlink()
        new(p,report)
        with self.assertRaisesRegex(ValueError,"unexpected recheck"):
            sc.audit_receipt(path)

    def test_changed_baseline(self):
        self.data["m128",sc.BASE,384]["ce"] *= 2
        with self.assertRaisesRegex(ValueError,"A7 selection replay"):
            self.score("bad")
        self.assertEqual(self.events,["select"])
