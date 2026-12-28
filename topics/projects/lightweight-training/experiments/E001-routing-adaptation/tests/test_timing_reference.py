"""CPU-only T5 tests. Synthetic durations, no GPU or execution directory."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image
import torch

from lt import timing_reference as t


class Host:
    side = 448

    def __init__(self):
        self.text = SimpleNamespace(encode=Mock(),tok=SimpleNamespace(decode=lambda _: "A"))
        self.calls = []
        self.models = []

    def visual(self,rgb):
        assert rgb.size == (448,448)
        value = rgb.getpixel((0,0))[0]
        self.calls.append(value)
        z = torch.arange(256*4.).reshape(256,4)+value
        return dict(z=z,h16=z.unsqueeze(-1),hw=(16,16))

    def pack(self,slots,prompt,model):
        self.models.append(model)
        return torch.cat([s["z"] for s in slots]),slots[-1]["idx"],[0,1],[]

    def logits(self,batch):
        return torch.tensor([[5.,1.,0.]])


def fake_cuda():
    return patch.multiple(torch.cuda,synchronize=Mock(),reset_peak_memory_stats=Mock(),
        memory_allocated=lambda:1,max_memory_allocated=lambda:2,max_memory_reserved=lambda:3)


class ColdResident(unittest.TestCase):
    def test_online_and_identical(self):
        host = Host()
        rgb = [Image.new("RGB",(32,32),(i,0,0)) for i in (1,2)]
        ref = host.visual(rgb[1].resize((448,448)))
        bank = {"ref":ref}
        prompt = {"letters":["A","B"]}
        model = object()
        with fake_cuda(), patch.object(t.t1,"inputs",wraps=t.t1.inputs) as route:
            for k in (256,64,16):
                cfg = dict(route="wide" if k<256 else "full",k=k,ref_k=[16])
                cold = t.t1.run_one(host,rgb,prompt,cfg,model)
                resident = t.resident_one(host,rgb[0],"ref",bank,prompt,cfg,model)
                for key in cold.keys()-{"elapsed_ns"}:
                    self.assertEqual(cold[key],resident[key])
                self.assertIs(route.call_args.args[0].refs[0],ref)
            self.assertEqual(len({id(c.args[0]) for c in route.call_args_list}),6)
            self.assertEqual(torch.cuda.synchronize.call_count,12)
        self.assertEqual(host.models,[model]*6)
        self.assertEqual(host.calls,[2]+[1,2,1]*3)
        self.assertEqual(host.text.encode.cache_clear.call_count,6)

    def test_raw_storage(self):
        raw = {k:torch.zeros(shape,dtype=torch.bfloat16) for k,shape in t.SHAPE.items()}
        raw["hw"] = (16,16)
        cpu = torch.device("cpu")
        h = t.signature(raw,cpu)
        self.assertEqual(t.BYTES,4456448)
        raw["h16"][0,0,1] = 1
        self.assertNotEqual(h,t.signature(raw,cpu))
        for bad in (dict(raw,z=raw["z"].float()),dict(raw,pool=[]),dict(raw,h16=raw["h16"][:4])):
            with self.assertRaises(ValueError):
                t.signature(bad,cpu)


@unittest.skipUnless(os.environ.get("LT_T5_REPLAY")=="1","requires registered T1")
class RegisteredParent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert os.environ["CUDA_VISIBLE_DEVICES"]==""
        cfg,meta,path = t.prior()
        spec = t.read(Path(os.environ["LT_EXP"])/"configs/t5.json")
        cls.c = {**cfg,**spec["common"],**spec["jobs"][0]}
        cls.names = t.validate(cls.c)
        cls.warm,cls.rows,sha = t.t1.timing_panel()
        t.validate_models(t.expand(meta["models"]),meta,cls.names,sha)
        cls.parent = t.load_lines(path)
        ix = {(x["qid"],x["repeat"],x["arm"]):x for x in cls.parent}
        cls.traces = []
        for rep in (-1,0,1,2):
            for i,r in enumerate(cls.warm if rep<0 else cls.rows):
                qid = r["questions"][r["field"]]["question_id"]
                for order,arm in enumerate(t.t1.arm_order(cls.names,i,max(0,rep))):
                    x = ix[qid,rep,arm.split("_",1)[1]]
                    ms = (200,150,140,100,75,70)[cls.names.index(arm)]
                    cls.traces.append(dict(x,order=order,arm=arm,elapsed_ns=ms*1000000))
        cls.prep = [dict(**d,bytes=t.BYTES,hashes={"h16":"a"*64,"z":"b"*64},elapsed_ns=1000000,
                    before=i*t.BYTES+1,after=(i+1)*t.BYTES+1,peak=(i+2)*t.BYTES,peak_reserved=(i+3)*t.BYTES,
                    reserved_before=i*t.BYTES+1,reserved_after=(i+2)*t.BYTES)
                    for i,(_,d) in enumerate(t.supports(cls.warm,cls.rows))]

    def test_dispatch_contract(self):
        from lt import dispatch
        self.assertEqual(dispatch.TIMEOUT,self.c["timeout_seconds"])
        self.assertEqual(t.t1.protocol(self.c),self.names)
        self.assertEqual(t.digest(t.ROOT/"provenance/pip.freeze"),self.c["env_hash"])
        for path,h in self.c["manifests"].items():
            self.assertEqual(t.digest(path),h)
        for k in self.c["timing_arms"]:
            self.assertEqual(t.digest(k["init"]),k["init_sha256"])
        for change in (dict(timing_reference="bad"),dict(timing_stages="bad"),dict(soft_limit=1700),
                       dict(parents=self.c["parents"][:1]),dict(timing_arms=self.c["timing_arms"][::-1])):
            with self.assertRaises(ValueError):
                t.validate(dict(self.c,**change))

    def test_replay_and_pairs(self):
        result = t.summary(self.warm,self.rows,self.names,self.traces,self.parent,self.prep)
        self.assertEqual(result["replay_exact"],3552)
        self.assertEqual(result["preparation"]["logical_bytes"],459*2**20)
        self.assertEqual(result["preparation"]["total_ms"],108.)
        self.assertEqual(len(result["paired"]),18)
        for v in result["paired"]:
            if v["reference"].startswith("cold_") and v["arm"].startswith("resident_"):
                self.assertEqual((v["speedup"],v["speedup_lo"],v["speedup_hi"]),(2.,2.,2.))
            if (v["reference"],v["arm"])==tuple(self.names[-2:]):
                self.assertEqual((v["delta_ms"],v["delta_ms_lo"],v["delta_ms_hi"]),(-5.,-5.,-5.))
        self.assertEqual(json.loads(json.dumps(result,allow_nan=False)),result)

    def test_mock_worker(self):
        # Run the worker loop on the locked panel. All GPU and device interfaces are mocks.
        model = object()
        models = {k:({"name":k},model) for k in self.names}
        meta = t.expand(t.prior()[1]["models"])
        ref = {x["reference"]:x["hashes"] for x in self.prep}
        stream = iter(self.traces)
        def run(q,cfg,m):
            x = next(stream)
            self.assertIs(m,model)
            self.assertEqual(q["question_id"],x["qid"])
            self.assertEqual(cfg["name"],x["arm"])
            skip = {"repeat","arm","index","order","group_id","view","reference","field","qid","answer"}
            return {k:v for k,v in x.items() if k not in skip}
        def observation(_,n):
            return dict(progress=n)
        host = SimpleNamespace(hits=0,writes=0,device="mock")
        rows = sum([t.load_lines(Path(f)) for f in self.c["manifests"]],[])
        with TemporaryDirectory(dir=os.environ["TMPDIR"]) as tmp, patch.multiple(t.t1,
                observation=observation,note=Mock(),images=lambda r:(None,None),
                arm_models=lambda *args:(models,meta),run_one=lambda h,r,*args:run(*args)), patch.multiple(
                t,resident_one=lambda h,r,s,b,*args:run(*args),prepare=lambda *args:(ref,self.prep),
                signature=lambda x,_:x):
            out = Path(tmp)
            t.t1.put(out,"request.json",dict(gpu=0))
            result = t.measure(host,rows,self.c,out,time.monotonic())
            self.assertTrue(result["complete"])
            self.assertEqual((result["processed"],result["warm_samples"]),(3456,96))
            self.assertEqual(t.read(out/"reference_final.json"),ref)
            self.assertEqual(t.read(out/"latency.json")["replay_exact"],3552)
            self.assertEqual(len(t.load_lines(out/"device.jsonl")),38)
            self.assertIsNone(next(stream,None))

    def test_missing_or_changed(self):
        for patch_item in (dict(first_id=-1),dict(positions="bad"),dict(options=[-1]),
                           dict(order=9),dict(arm=self.names[-1])):
            # Only mutate one warm request. Repeated-measurement checks alone would miss this.
            trace = [dict(self.traces[0],**patch_item),*self.traces[1:]]
            with self.assertRaises(ValueError):
                t.quality_replay(self.warm,self.rows,self.names,trace,self.parent)
        with self.assertRaises(ValueError):
            t.quality_replay(self.warm,self.rows,self.names,self.traces[:-1],self.parent)
        with self.assertRaises(ValueError):
            t.prep_stats(self.prep[:-1],self.warm,self.rows)


if __name__=="__main__":
    unittest.main()
