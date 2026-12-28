"""A14 CPU tests. The optional fixture reads only A8/A2/A6 training evidence."""
import gzip
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from lt import tail_seeds as t


def examples():
    reports = {}
    for i,(a,s) in enumerate(t.CELLS):
        rid = f"20261228T000000Z-gpu41-{i:032x}"
        reports[t.seed.owner(a,"original",s)] = dict(
            arch=a,seed=s,mode="original",panel=t.PANEL,steps=384,stream=t.rt.STREAM,
            unique=3072,presentations=3072,unique_labels=9216,labels=9216,runs=[dict(run=rid)],
            saved={"288":dict(run=rid,file=f"{i:064x}"),"384":dict(run=rid)})
    return reports


class Tails(unittest.TestCase):
    def setUp(self):
        self.work = TemporaryDirectory(dir=t.ROOT/"tmp")
        self.addCleanup(self.work.cleanup)
        self.path = Path(self.work.name)
        self.parents = examples()
        t.new(self.path/"summary.json",dict(preflight=True))
        self.spec = t.grid(self.path,self.parents)
        self.jobs = t.recipes(self.spec)
        self.recipe = self.jobs["A14-tail-m512-17"]

    def test_protocol(self):
        self.assertEqual(self.spec["batch"],"A14.train")
        self.assertEqual(len(self.spec["jobs"]),4)
        self.assertEqual(set(self.jobs),{f"A14-tail-{a}-{s}" for a,s in t.CELLS})
        for job in self.jobs.values():
            values = t.rates(job)
            self.assertEqual(values[:288],[1e-4]*288)
            self.assertEqual((values[335],values[-1]),(5e-5,0.))
            self.assertEqual(sum(x>0 for x in values),383)
            self.assertEqual(job["save_steps"],[336,384])
            a,s = job["arch"],job["seed"]
            ref = self.parents[f"A9-original-{a}-{s}"]["saved"]["288"]
            self.assertEqual(job["schedule_fork_sha256"],ref["file"])
            self.assertEqual(Path(job["schedule_fork"]),t.RUNS/ref["run"]/"step-00288.pt")
            c = dict(job,soft_limit=1580,source_hash="hash",source_dir="snapshot",commit="abc")
            t.exact(c,job)
            for change in (dict(seed=42),dict(k=16),dict(epochs=4),dict(arch="m1536"),dict(action="eval"),
                           dict(tail_seeds=1),dict(save_steps=[384]),dict(init="x"),dict(soft_limit=1590),
                           dict(schedule="constant"),dict(lr=5e-5),dict(tail_steps=95),dict(parents=[]),
                           dict(schedule_fork="xx"),dict(schedule_fork_sha256="xx"),dict(resume_sha256="xx"),
                           dict(manifests={}),dict(panels=["warm"]),dict(objects_per_step=8.)):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    t.exact(dict(c,**change),job)

    def test_uris_and_ownership(self):
        name = "A9-original-m512-17"
        r = self.parents[name]
        d = "20261228T000000Z-gpu41-"+"a"*32
        r["runs"].append(dict(run=d))
        with self.assertRaises(ValueError):
            t.grid(self.path,self.parents)
        r["saved"]["384"]["run"] = d
        spec = t.grid(self.path,self.parents)
        self.assertEqual(spec["jobs"][0]["parents"],[r["runs"][0]["run"],d])
        r["saved"]["288"]["run"] = "../not-a-run"
        with self.assertRaises(ValueError):
            t.grid(self.path,self.parents)
        for invalid in ("..","foo/../../other","",d+"/file"):
            with self.assertRaises(ValueError):
                t.run_dir(invalid)
        for change in (dict(mode="repeat"),dict(seed=2026),dict(steps=288),dict(stream="wrong")):
            changed = examples()
            changed[name].update(change)
            with self.assertRaises(ValueError):
                t.grid(self.path,changed)

    def test_preflight_cannot_supply_runs(self):
        module = t.private(t)
        module.ROOT = self.path
        path = self.path/"scores"/"mock"
        path.mkdir(parents=True)
        t.new(path/"summary.json",dict(preflight=True))
        with self.assertRaisesRegex(ValueError,"A9 training acceptance"):
            module.load_a9(path)
        with self.assertRaises(ValueError):
            t.precheck(dict(action="train",tail_seeds=False))

    def test_precheck_recipe_binding(self):
        # The formal A9 receipt and A14 snapshot do not exist during development.
        # Only substitute those file bindings in a private test instance.
        m = t.private(t)
        m.EXP,m.SPEC = self.path,"summary.json"
        m.source = lambda c,extra: None
        m.read = lambda path: self.spec
        m.load_a9 = lambda path: self.parents
        m.parent_parts = lambda report,job: (report["seed"],job["label"])
        for r in self.jobs.values():
            c = dict(r,source_dir=str(self.path),source_hash="mock",commit="mock",soft_limit=1580)
            self.assertEqual(m.precheck(c),(c["seed"],f"A9-original-{c['arch']}-{c['seed']}"))
            for change in (dict(label="A9-original-m512-17"),dict(label="A14-tail-t320-42"),
                           dict(schedule_fork_sha256="wrong"),dict(a9_training_sha256="wrong"),
                           dict(schedule="constant"),dict(parents=[])):
                with self.assertRaises(ValueError):
                    m.precheck(dict(c,**change))
        self.spec["jobs"][0]["arch"] = "t320"
        with self.assertRaisesRegex(ValueError,"grid"):
            m.precheck(c)

    def test_shards(self):
        parts = [self.path/"first",self.path/"last"]
        order = [dict(i=i,k=1,qids=[str(i)],route="pool") for i in range(384)]
        for d,lo,hi in zip(parts,(0,312),(312,384),strict=True):
            d.mkdir()
            t.new(d/"stream.json",order)
            t.new(d/"result.json",dict(initial_step=lo,step=hi,training_routes={"pool":hi-lo}))
            t.new(d/"evidence.json",{})
            with gzip.open(d/"inputs.jsonl.gz","xt") as f, (d/"updates.jsonl").open("x") as log:
                for i in range(lo,hi):
                    item = dict(order[i],step=i,slots=[dict(idx=[0])]*2,ce=[.25])
                    f.write(json.dumps(item)+"\n")
                    log.write(json.dumps(dict(step=i+1,ce=.25))+"\n")
        fork = parts[0]/"step-00288.pt"
        fork.write_bytes(b"test-only file lock")
        c = dict(arch="m512",objects_per_step=1,ref_k=[1],schedule_fork=str(fork),
                 schedule_fork_sha256=t.digest(fork))
        private = t.scheduled(c,parts)
        self.assertEqual(private.original(c,order),(parts[0],{}))
        with private.gzip.open(parts[0]/"inputs.jsonl.gz","rt") as logs:
            self.assertEqual([json.loads(v)["i"] for v in logs],list(range(384)))
        with self.assertRaises(ValueError):
            t.scheduled(c,parts[::-1]).original(c,order)
        with self.assertRaises(ValueError):
            t.scheduled(dict(c,schedule_fork_sha256="wrong"),parts)

    def test_update_rejections(self):
        good = dict(step=289,ce=.25,lr=t.rates(self.recipe)[288],grad=5.,up=3.,down=4.,
                    param_norm=10.,update_norm=1.,relative_update=.1,seconds=1.,elapsed=3.,peak=5)
        result = dict(peak_bytes=5,wall_s=5.,optimizer_s=2.,mean_ce=.25)
        t.verify_update_times([good],result)
        t.sl.update(good,289,good["lr"],[.25]*8,True)
        for change in (dict(grad=2.),dict(ce=.3),dict(update_norm=0.),dict(lr=1e-4),
                       dict(relative_update=.2),dict(up=float("nan"))):
            with self.assertRaises(ValueError):
                t.sl.update(dict(good,**change),289,good["lr"],[.25]*8,True)
        for change in (dict(peak=6),dict(elapsed=6.),dict(elapsed=.25),dict(seconds=3.)):
            with self.assertRaises(ValueError):
                t.verify_update_times([dict(good,**change)],result)
        with self.assertRaises(ValueError):
            t.verify_update_times([good,good],result)
        with self.assertRaises(ValueError):
            t.verify_inputs([],[],good,dict(good,grad=3.))

    @unittest.skipUnless(os.getenv("A14_CHECK_ORIGINAL")=="1","requires A8 training artifacts")
    def test_a8_rehearsal(self):
        t.code(t.EXP,None,{})
        for a in t.ARCHES:
            d = t.run_dir(t.A8[a][0])
            cfg = t.read(d/"config.json")
            recipe = {k:v for k,v in cfg.items() if k not in t.META}
            parent = Path(cfg["schedule_fork"]).parent
            old = t.read(parent/"config.json")
            files = t.read(parent/"evidence.json")
            ref = {"saved":{str(i):dict(run=parent.name,file=files[f"step-{i:05d}.pt"]["sha256"],
                                  weights=t.read(d/"schedule.json")["initial"] if i==288 else
                                          t.read(parent/"result.json")["model_hash"]) for i in (288,384)}}
            anchor = t.anchor(a)
            self.assertEqual(anchor[0]["reference_inputs"],
                             "5ce2b7bc43529c9b5c77b07a25d00d4bb88ea379a1aa14e12c4a9a1b2a6430e4")
            private = t.scheduled(dict(cfg,tail_seeds=True),[parent])
            self.assertIsNot(private.ORIGINAL,t.st.ORIGINAL)
            self.assertEqual(private.original(dict(cfg,tail_seeds=True),t.read(parent/"stream.json"))[0],parent)
            # The fixture has a historical A2/A6 parent and no A14 snapshot.
            # Override those bindings only in a local module, retaining all numerical checks.
            m = t.private(t)
            m.seed = SimpleNamespace(owner=t.seed.owner,roster=lambda:({}, {old["label"]:old}))
            m.parent_parts = lambda r,j: [parent]
            m.source = lambda c,extra: t.source(c,{})
            m.SPEC = "configs/a8-fork.json"
            report,history,control = m.audit(d,recipe,ref,anchor)
            rows = list(t.steps(report,history,control))
            self.assertEqual(len(rows),384)
            self.assertEqual(sum(u["inherited"] for u in rows),288)
            self.assertEqual((rows[-1]["objects"],rows[-1]["questions"]),(3072,9216))
            self.assertEqual((rows[-1]["added_objects"],rows[-1]["added_questions"]),(768,2304))
            self.assertEqual(rows[-1]["update_norm"],0.)
            self.assertEqual(set(report["saved"]),{336,384})
            self.assertGreater(report["motion"][384]["distance_to_constant"],0)
            self.assertEqual(report["full_exposure"],anchor[1]["full_exposure"])
            self.assertEqual(t.digest(parent/"evidence.json"),t.st.ORIGINAL[a][1])


if __name__=="__main__":
    unittest.main()
