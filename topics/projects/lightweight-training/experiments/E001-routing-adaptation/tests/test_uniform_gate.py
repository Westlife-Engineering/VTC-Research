"""W3. Replay the frozen side-channel alteration without any development records."""
import json
import os
import unittest
from unittest.mock import patch

import torch

from lt import uniform_gate as gate
from lt import uniform_gate_audit as audit
from lt.host import slot_info
from lt.learn import inputs
from lt.routes import Routes
from lt.routes_map_extract import load


def jobs():
    cfg=audit.read(audit.PLAN)
    return [dict(cfg["common"],**j,start=0,stop=None,stride=1,side=448,taps=[16],slots=[0],
                 ref_k=[16],seed=42,fields=list(audit.w.fo.FIELDS)) for j in cfg["jobs"]]


def fixture(c):
    k=c["k"]
    x=torch.rand(k,13)
    x[:,8]=.2
    m=dict(name="wide",evidence=c["feature"],control="aligned",quadrant_signal=c["readout"],flip=None,
           w2=dict(gap=.2,own=.2,applied=.2,donor=None))
    return dict(extra=x,idx=torch.arange(k),meta=m)


class Tests(unittest.TestCase):
    def test_quantile(self):
        s=(.1,.2,.2,.3,.6,.9)
        self.assertEqual(gate.reverse_quantile(s,0),.9)
        self.assertEqual(gate.reverse_quantile(s,1),.1)
        self.assertAlmostEqual(gate.reverse_quantile(s,.2),.45)
        self.assertAlmostEqual(gate.reverse_quantile(s,.25),.25)
        self.assertEqual(gate.reverse_quantile((.2,.2),.2),.2)
        with self.assertRaises(ValueError):
            gate.reverse_quantile(s,float("nan"))

    def test_calibrated(self):
        with patch.object(gate,"SHA","wrong"):
            gate.calibrated.cache_clear()
            with self.assertRaises(ValueError):
                gate.calibrated(16)
        for k in (16,64):
            s,mean,h=gate.calibrated(k)
            self.assertEqual(tuple(gate.reverse_quantile(s,x) for x in s),s[::-1])
            self.assertEqual(len(set(s)),384)

    def test_apply(self):
        self.assertEqual(len(jobs()),8)
        for c in jobs():
            slot=fixture(c)
            prior=slot["extra"].clone()
            gate.apply(slot,c)
            self.assertTrue(torch.equal(prior[:,:8],slot["extra"][:,:8]))
            self.assertTrue(torch.equal(prior[:,9:],slot["extra"][:,9:]))
            self.assertTrue(torch.all(slot["extra"][:,8]==slot["meta"]["w2"]["applied"]))
            self.assertEqual(slot["meta"]["w2"]["own"],.2)
            with self.assertRaises(ValueError):
                gate.apply(slot,c)
            for changes in (dict(action="train",objects_per_step=8),dict(micro_eval=1),dict(panels=["tune"]),
                            dict(uniform_gate=dict(c["uniform_gate"],mean=0.)),dict(k=128)):
                with self.assertRaises(ValueError):
                    gate.apply(fixture(c),dict(c,**changes))

    @unittest.skipUnless(os.environ.get("W3_TRAIN")=="1","registered W2 training logs only")
    def test_actual(self):
        plan,stats=audit.build()
        self.assertEqual(len(plan["jobs"]),8)
        with (audit.ROOT/"manifests/tune.jsonl").open() as f:
            row=json.loads(f.readline())
        r=Routes(load(row["view_id"],row["image_sha256"])[0],
                 [load(row["support_view_ids"][0],row["support_sha256s"][0])[0]])
        for c in jobs():
            old=dict(c)
            old.pop("uniform_gate")
            q=inputs(r,"wide",c["k"],c)
            ref=inputs(r,"wide",c["k"],old)
            self.assertTrue(torch.equal(q[0]["z"],ref[0]["z"]))
            self.assertTrue(torch.equal(q[1]["z"],ref[1]["z"]))
            self.assertTrue(torch.equal(q[1]["extra"][:,:8],ref[1]["extra"][:,:8]))
            self.assertTrue(torch.equal(q[1]["extra"][:,9:],ref[1]["extra"][:,9:]))
            q=slot_info(q)[1]
            value=q["meta"]["w2"]["applied"]
            self.assertEqual(q["signal_sha256"],audit.w.follow.signal_hash(q["idx"],q["meta"]["preference"],value))


if __name__=="__main__":
    unittest.main()
