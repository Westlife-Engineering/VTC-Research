"""CPU-only independent tests of K4 evidence reconstruction. No K4 run access."""
from copy import deepcopy
import os
from pathlib import Path
import unittest

import torch

from lt import depth_trace as audit
from lt.host import tensor_hash
from lt.key_depth import ARMS, masks, schedule


class Trace(unittest.TestCase):
    def test_stage_pin(self):
        smoke=dict(label="K4-smoke-wide",panels=["dev1"],stop=8)
        full=dict(label="K4-full-div",panels=["dev1","dev2"],stop=None)
        self.assertNotEqual(audit.share_pin(smoke),audit.share_pin(full))
        self.assertEqual(audit.share_pin(full),audit.digest(audit.k1.EXP/"lt/key_share.py"))
        for c in (dict(smoke,stop=None),dict(full,stop=8),dict(smoke,label=full["label"])):
            with self.assertRaises(ValueError):
                audit.share_pin(c)

    def setUp(self):
        self.idx = list(range(3,195,3))
        self.core = self.idx[1::4]
        self.lengths = [98,133,104,129]
        self.start = 25
        self.packed = [(torch.empty(n,8,dtype=torch.bfloat16),torch.empty(3,n),None,
                        [(2,18),(self.start,self.start+64)]) for n in self.lengths]

    def build(self, arm):
        gain = int(arm[-1])
        _,bank = masks(self.packed,torch.tensor(self.idx),torch.tensor(self.core),gain)
        calls = list(schedule(arm))
        r = dict(arm=arm,applied=calls,layers=list(range(28)),start=self.start,end=self.start+64,
                 lengths=self.lengths,logits="a"*64,masks={k:tensor_hash(t) for k,t in bank.items()})
        policy = dict(arm=arm,active=self.core,core=self.core,gain=gain,inner_gain=1,
                      open_layers=[j for j,x in enumerate(calls) if x=="open"])
        return r,[{},dict(idx=self.idx,meta=dict(key_depth=policy))]

    def test_masks(self):
        for arm in ARMS:
            r,slots = self.build(arm)
            audit.verify_record(r,arm,slots,self.core,self.start,self.lengths)
            for k in ("core","open","dense"):
                bad = deepcopy(r)
                bad["masks"][k] = "b"*64
                with self.assertRaises(ValueError):
                    audit.verify_record(bad,arm,slots,self.core,self.start,self.lengths)

    def test_order_and_spans(self):
        r,slots = self.build("early4")
        for override in (dict(applied=r["applied"][::-1]),dict(end=self.start+63),
                         dict(lengths=self.lengths[::-1]),dict(layers=[0]*28),dict(arm="late4"),
                         dict(logits="abc")):
            with self.assertRaises(ValueError):
                audit.verify_record({**r,**override},"early4",slots,self.core,self.start,self.lengths)
        slots[-1]["meta"]["key_depth"]["inner_gain"]=4
        with self.assertRaises(ValueError):
            audit.verify_record(r,"early4",slots,self.core,self.start,self.lengths)

    @unittest.skipUnless(os.environ.get("LT_ROOT") and audit.k1.fo.TOKENIZER.exists(),
                         "requires local registered K1 inputs")
    def test_k1(self):
        root = Path(os.environ["LT_ROOT"])
        tok = audit.tokenizer()
        rows = audit.load_panels(root/"manifests",["dev1"],1,[])["dev1"][:8]
        for base in ("wide","div"):
            controls = audit.anchors(root,"wide",base,rows)
            for row,old in zip(rows,controls,strict=True):
                self.core,self.start,self.lengths = audit.geometry(tok,row,old)
                self.idx = old["both"][0]["slots"][-1]["idx"]
                self.packed = [(torch.empty(n,8,dtype=torch.bfloat16),torch.empty(3,n),None,
                               [(2,18),(self.start,self.start+64)]) for n in self.lengths]
                for arm,key in audit.REPLAY.items():
                    r,slots = self.build(arm)
                    audit.verify_record(r,arm,slots,self.core,self.start,self.lengths)
                    ref = old[key][1]
                    route = base+"__"+arm
                    predicted = [dict(p,run_id="test",adapter="k4_wide",route=route,layout_id=1) for p in ref]
                    audit.replay(arm,predicted,ref,"test","k4_wide",route,1,tok)
                    bad = deepcopy(predicted)
                    bad[-1]["logits"][0] += .01
                    with self.assertRaises(ValueError):
                        audit.replay(arm,bad,ref,"test","k4_wide",route,1,tok)
                    route = base+"__core4"
                    for p in bad:
                        p["route"] = route
                    audit.replay("core4",bad,ref,"test","k4_wide",route,1,tok)
                    bad[0]["question_id"] = "other"
                    with self.assertRaises(ValueError):
                        audit.replay("core4",bad,ref,"test","k4_wide",route,1,tok)


    @unittest.skipUnless(os.environ.get("LT_K4_K1_GRID")=="1", "opt-in complete registered K1 grid")
    def test_k1_grid(self):
        root = Path(os.environ["LT_ROOT"])
        rows = sum(audit.load_panels(root/"manifests", ["dev1","dev2"], 1, []).values(), [])
        count = 0
        for w in ("wide","full"):
            for b in ("wide","div"):
                anchors = audit.anchors(root,w,b,rows)
                for row,old in zip(rows,anchors,strict=True):
                    core,start,lengths = audit.geometry(audit.tokenizer(),row,old)
                    idx = old["both"][0]["slots"][-1]["idx"]
                    packed = [(torch.empty(n,1,dtype=torch.bfloat16),torch.zeros(3,n),None,
                               [(18,34),(start,start+64)]) for n in lengths]
                    for g in (1,4):
                        _,bank = masks(packed,torch.tensor(idx),torch.tensor(core),g)
                        actual = {n:tensor_hash(v) for n,v in bank.items()}
                        expected = audit.mask_hashes(tuple(lengths),start,tuple(v in core for v in idx),g)
                        self.assertEqual(actual,expected)
                        count += len(actual)
        self.assertEqual(count,9216)


if __name__ == "__main__":
    unittest.main()
