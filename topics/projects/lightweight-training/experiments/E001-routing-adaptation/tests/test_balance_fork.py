"""DScale9 CPU tests. Synthetic manifests, training logs and checkpoints, no registry."""
from contextlib import ExitStack, redirect_stdout
from importlib.util import module_from_spec, spec_from_file_location
from io import StringIO
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from lt import balance_fork as bf, continuation, learn, scale_fork as sf, worker
from lt.worker import put, seed_all


def private(name,path):
    spec = spec_from_file_location(name,path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fixture = private("_balance_fixture", Path(__file__).with_name("test_scale_fork.py"))


def panels():
    """Fill the exact 288-step margins by rotating eight-position blocks."""
    def row(j):
        return dict(group_id=j, camera="C0", category=(j%768)//32,
                    visibility=(["normal"]*2+["visible"]*4+["invisible"]*2)[j%8],
                    prompt=str(j))

    prefix = [row(i) for i in range(3072)]
    new = [row(i+3072) for i in range(2304)]
    matched = list(new)
    for w in range(3):
        base = 768*w
        for step in range(96):
            i = base+8*step
            # 12 normal triples, 19 invisible triples, then one mixed or visible triple.
            secondary = 0 if step < 36 else 6 if step < 93 else 3
            if w == 0 and step >= 93:
                secondary = 0 if step==93 else 6
            for offset in [2,secondary]+([4] if step<15+(w==1) else []):
                matched[i+offset] = prefix[i+offset]
        # Two directions of excess, ten swaps per window, retaining the Yes/No margin.
        for step in range(10):
            a,b = matched[base+8*step], matched[base+8*step+390]
            a["category"],b["category"] = b["category"],a["category"]
    random = list(matched)
    prefix[2304] = dict(prefix[0],group_id=2304)
    random[0] = prefix[2304]
    return prefix,new,matched,random


class Paired(unittest.TestCase):
    def test_full_panel(self):
        identity = bf.paired(*panels())
        self.assertEqual((identity["shared_objects"],identity["new_objects"],identity["common_replays"]),
                         (622,1682,621))
        self.assertEqual(identity["matched_excess"],60)

    def test_failures(self):
        for reason in ("modified training row","source route","suffix groups","paired positions",
                       "identical replay sets","window route camera product","matched product balance",
                       "DScale3 status order","matched three-state excess"):
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError,reason):
                prefix,new,matched,random = panels()
                if reason == "modified training row":
                    matched[0] = dict(matched[0],prompt="edited")
                elif reason == "source route":
                    matched[1],matched[2] = matched[2],matched[1]
                elif reason == "suffix groups":
                    random[0] = random[1]
                elif reason == "paired positions":
                    random[1],random[25] = random[25],random[1]
                elif reason == "identical replay sets":
                    random = list(matched)
                elif reason == "window route camera product":
                    random[0]["category"] += 1
                elif reason == "matched product balance":
                    matched[1]["category"] += 1
                elif reason == "DScale3 status order":
                    new[0]["visibility"] = "visible"
                else:
                    matched[8]["category"],matched[398]["category"] = matched[398]["category"],matched[8]["category"]
                bf.paired(prefix,new,matched,random)


class Protocol(unittest.TestCase):
    def test_roster_lock_and_drift(self):
        with ExitStack() as stack:
            root = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=bf.ROOT/"tmp")))
            for name in ("manifests","configs"):
                (root/name).mkdir()
            (root/bf.BASE_SPEC).write_bytes((bf.EXP/bf.BASE_SPEC).read_bytes())
            (root/"BALANCE-EVAL.md").write_bytes(b"synthetic protocol")
            stack.enter_context(patch.multiple(bf,ROOT=root,EXP=root,PREREG=root,
                                PLAN_SHA=bf.digest(root/"BALANCE-EVAL.md")))
            for panel in bf.PANELS:
                bf.path_for(panel).write_text(panel)
            hashes = {p:bf.digest(bf.path_for(p)) for p in bf.PANELS}
            put(root,"balance.json",dict(manifests=hashes))
            spec = bf.specification()
            put(root/"configs","balance-fork.json",spec)
            self.assertEqual(spec["batch"],"DScale9")
            self.assertEqual([j["label"] for j in spec["jobs"]],
                             [f"DScale9-{arm}-{a}" for arm in ("matched","random") for a in bf.ARCHES])
            self.assertEqual(spec["common"],bf.st.read(root/bf.BASE_SPEC)["common"])
            job = spec["jobs"][0]
            parent = Path(job["balance_fork"]).parent
            old = dict(commit="cpu",source_dir="cpu",source_hash="mock",soft_limit=1580,
                       timeout_seconds=1740,slots=[0],ref_k=[16])
            files = {"step-00384.pt":{"sha256":job["balance_fork_sha256"]}}
            fake = SimpleNamespace(locked_parent=lambda arch:(parent,old,files))
            stack.enter_context(patch.object(bf,"sf",fake))
            p, = job["panels"]
            c = {**old,**spec["common"],**job,"manifests":{str(bf.path_for(p)):hashes[p]}}
            bf.precheck(bf._Config(c))
            for change in [dict(lr=2e-4),dict(k=16),dict(epochs=2),dict(slots=[1]),
                           dict(parents=[parent.name]),dict(require_cache=False),dict(soft_limit=1590),
                           dict(save_steps=[672]),dict(arch="m128"),dict(manifests={}),
                           dict(balance_panel_sha256="other"),dict(balance_fork_sha256="bad"),
                           dict(balance_lock_sha256="bad"),dict(panels=[bf.NEW]),dict(scale_fork="bad"),
                           dict(label="DScale9-random-m512"),dict(resume=str(root/"other.pt"))]:
                with self.subTest(change=change),self.assertRaises(ValueError):
                    bf.precheck(dict(c,**change))
            bf.path_for(bf.PANELS[1]).write_text("other arm changed")
            with self.assertRaisesRegex(ValueError,"manifest"):
                bf.precheck(c)

    def test_private_engine(self):
        with patch.object(bf,"locks",return_value=({},"fixture")):
            engine = bf._engine("m512")
        self.assertIsNot(engine.fit.observed,sf.fit.observed)
        self.assertIsNot(engine.precheck,sf.precheck)
        self.assertIsNot(engine.st.read,sf.st.read)
        c = bf._Config(balance_fork="file",balance_fork_sha256="hash")
        self.assertEqual((c["scale_fork"],c["scale_fork_sha256"]),("file","hash"))
        self.assertNotIn("scale_fork",c)
        self.assertEqual(continuation.protocol(c),json.loads(json.dumps(c)))


class CPUFork(unittest.TestCase):
    def test_mixed_resume_and_audit(self):
        with ExitStack() as stack:
            root = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=bf.ROOT/"tmp")))
            stack.enter_context(redirect_stdout(StringIO()))
            panel = bf.PANELS[0]
            stack.enter_context(patch.object(bf,"locks",return_value=(dict.fromkeys(bf.PANELS,"fake"),"lock")))
            engine = bf._engine("m512")
            stack.enter_context(patch.object(bf,"_engine",return_value=engine))
            stack.enter_context(patch.multiple(bf,ROOT=root,EXP=root,WINDOW_OLD=(3,3,2),FORK=3,END=6,SAVES=[4,5,6]))
            engine.ROOT,engine.FORK,engine.END,engine.SAVES = root,3,6,[4,5,6]
            # Only the private modules see the fake device and miniature training data.
            cpu = SimpleNamespace(**dict(vars(torch),cuda=SimpleNamespace(
                get_rng_state=lambda:torch.zeros(16,dtype=torch.uint8),set_rng_state=lambda x:None,
                synchronize=lambda:None,max_memory_allocated=lambda:0)))
            wk = private("lt._balance_worker",worker.__file__)
            engine.learn = private("lt._balance_learn",learn.__file__)
            engine.st = private("lt._balance_schedule",sf.st.__file__)
            engine.continuation = private("lt._balance_continuation",continuation.__file__)
            engine.sl = private("lt._balance_sl",sf.sl.__file__)
            wk.torch = engine.torch = engine.learn.torch = engine.continuation.torch = cpu
            engine.continuation.ROOT = root
            engine.st.learn,engine.st.read = engine.learn,bf._read
            engine.snapshot = engine.learn.snapshot = engine.st.snapshot = wk.snapshot
            engine.restore = wk.restore
            engine.learn.frozen_init = lambda c,h:fixture.Tiny()
            engine.learn.inputs = fixture.fake_inputs
            prefix = [fixture.fixture(i) for i in range(24)]
            new = [fixture.fixture(i) for i in range(24,48)]
            rows = [prefix[i] if i%8 < bf.WINDOW_OLD[i//8] else new[i] for i in range(24)]
            c = dict(action="train",arch="m512",fields=list(sf.SINGLES),slots=[0],k=64,ref_k=[16],
                     routes=sf.fit.ROUTES,lr=1e-4,objects_per_step=8,soft_limit=1580,save_steps=bf.SAVES,
                     parents=["parent"],label="DScale9-matched-m512",source_dir=str(root),source_hash="mock",
                     panels=[panel],manifests={panel:"fake"})
            parent,witness = (root/"runs"/v for v in ("parent","witness"))
            seed_all(42)
            for path,data in ((witness,new),(parent,prefix)):
                path.mkdir(parents=True)
                result = engine.learn.train(fixture.FakeHost(),data,c,path,time.monotonic())
            point = parent/"step-00003.pt"
            c.update(balance_fork=str(point),balance_fork_sha256=sf.digest(point))
            reference = sf.replay_inputs(parent) | sf.replay_inputs(witness)
            info = dict(shared_objects=8,new_objects=16,replay_by_window=[3,3,2])
            locks = dict(prefix="prefix",suffix="new",supports=1,excluded=0)
            stack.enter_context(patch.multiple(bf,sources=lambda p:(new,locks),paired=lambda *args:info,
                                historical=lambda *args:(reference,{}),sf=SimpleNamespace(manifest=lambda *a:rows)))
            engine.manifest = lambda p,*a:prefix if p.stem==bf.PREFIX else rows
            engine.precheck = lambda cfg:(parent,c,{})
            engine.ancestor = lambda *a:(torch.load(point,map_location="cpu",weights_only=False),
                                         learn.stream(prefix,c),dict(weights=result["model_hash"]))
            engine.sl.training = lambda p:prefix

            def run(name,cfg):
                out = root/"runs"/name
                out.mkdir()
                host = fixture.FakeHost()
                ans = bf.train(host,rows,cfg,out,time.monotonic())
                ans.update(items=24,cache_hits=host.hits,cache_writes=0,wall_s=10,peak_bytes=0)
                put(out,"config.json",cfg)
                put(out,"request.json",dict(config_sha256=sf.digest(out/"config.json")))
                put(out,"result.json",ans)
                put(out,"exit.json",dict(seconds=11,rc=0 if ans["complete"] else 75,
                                         status="passed" if ans["complete"] else "incomplete"))
                saves = sf.st.read(out/"fork_delta.json")["saved"]
                log = [json.dumps(dict(saved=s["file"],model=s["model"],sha256=s["sha256"])) for s in saves]
                (out/"stdout.log").write_text("\n".join(log)+"\n")
                return out,ans

            full,ans = run("full",c)
            self.assertEqual(ans["historical_inputs_verified"],24)
            partial,short = run("partial",dict(c,soft_limit=1))
            self.assertFalse(short["complete"])
            resume = partial/"step-00004.pt"
            cfg = dict(c,parents=["parent","partial"],resume=str(resume),resume_sha256=sf.digest(resume))
            final,done = run("final",cfg)
            self.assertEqual(done["historical_inputs_verified"],16)
            self.assertTrue(sf.st.identical(*(torch.load(d/"step-00006.pt",map_location="cpu",weights_only=False)
                                             for d in (full,final))))
            self.assertEqual(sf.digest(point),c["balance_fork_sha256"])
            with self.assertRaisesRegex(ValueError,"resume lock"):
                run("bad_resume",dict(cfg,resume_sha256="bad"))

            def receipt(d,config,complete):
                files = {p.name:dict(sha256=sf.digest(p)) for p in d.iterdir()}
                return dict(run=d.name,files={}),files,(d/"stdout.log").read_text().splitlines()

            engine.fit.receipt = receipt
            engine.fit.PARAMS = {"m512":done["trainable"]}
            index = {}
            for name in ["lt/"+m+".py" for m in ("balance_fork","scale_fork","fit_training","supervision_ledger",
                         "schedule_train","continuation","learn","host","routes")]+[bf.SPEC,bf.BASE_SPEC]:
                path = root/name
                path.parent.mkdir(exist_ok=True)
                path.touch()
                index[name] = sf.digest(path)
            put(root,"sha256.json",index)
            summary,evidence,history,book,own = bf.audit(final)
            self.assertEqual([h["lr"] for h in history],[1e-4]*6)
            self.assertEqual((summary["events"],evidence["full_exposure"]["questions"]),(24,144))
            self.assertEqual((book.summary()["objects"],own.summary()["objects"]),(40,24))
            book.prefixes[5]["semantic"] -= 1
            with self.assertRaisesRegex(ValueError,"semantic"):
                bf.coverage(summary,evidence,history,book,own)
            for i in (0,5):
                key = rows[i]["view_id"]
                with patch.dict(reference,{key:"changed"}), self.assertRaisesRegex(ValueError,"routed input drift"):
                    bf.audit(final)
            self.assertFalse(torch.cuda.is_initialized())


if __name__ == "__main__":
    unittest.main()
