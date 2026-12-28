import copy
import json
import os
from pathlib import Path
import unittest

import numpy as np

from lt import reliability_audit as audit


class ReliabilityAuditTest(unittest.TestCase):
    def test_formula(self):
        self.assertEqual(audit.rule([.25,0,0,0])["gap"],.5)
        self.assertAlmostEqual(audit.rule([.25,0,0,0])["angle"],1.)
        a = audit.rule([1,2,4,1])
        b = audit.rule([12,14,18,12])
        self.assertEqual(a["preference"],b["preference"])
        self.assertEqual(a["angle"],b["angle"])
        self.assertGreater(b["gap"],a["gap"])
        self.assertEqual(audit.rule([1]*4)["preference"],[0]*4)
        with self.assertRaises(ValueError):
            audit.rule([np.nan]*4)

    def test_rotation(self):
        from lt.reliability_gate import donors
        for step in range(48):
            window = list(range(8*step,8*step+8))
            ix = [audit.donor(i,"permuted_gap") for i in window]
            self.assertEqual(ix,[window[j] for j in donors(step,8)])
            self.assertEqual(sorted(ix),window)
            self.assertFalse(any(i==j for i,j in zip(window,ix)))

    def test_signal(self):
        slots = []
        for i in range(8):
            x = [(i+1)/10,0,-.3,.04]
            s = audit.rule(x)
            d = audit.donor(i,"permuted_gap")
            g = audit.rule([(d+1)/10,0,-.3,.04])["gap"]
            w = dict(scores=x,own=s["gap"],donor=d,applied=g,**{n:s[n] for n in ("cue","gap","angle")})
            spec = audit.read(audit.PLAN)["jobs"][0]["readout"]
            m = dict(w2=w,quadrant_signal=spec,evidence="w1_shape_q_local",hw=[16,16],k=16,control="aligned",flip=None,name="wide",preference=s["preference"])
            idx = list(range(16))
            slots.append(dict(meta=m,idx=idx,sources=[[i] for i in idx],
                signal_sha256=audit.follow.signal_hash(idx,s["preference"],g)))
        audit.verify_signals(slots,"permuted_gap",16,True)
        with self.assertRaisesRegex(ValueError,"donor"):
            audit.verify_signals(slots,"permuted_gap",16,False)
        bad = copy.deepcopy(slots)
        bad[0]["meta"]["w2"]["donor"]=0
        with self.assertRaisesRegex(ValueError,"donor"):
            audit.verify_signals(bad,"permuted_gap",16,True)
        bad = copy.deepcopy(slots)
        bad[3]["signal_sha256"]="bad"
        with self.assertRaisesRegex(ValueError,"payload"):
            audit.verify_signals(bad,"permuted_gap",16,True)

    def test_stats(self):
        views = []
        for i in range(48):
            state = ("visible","visible","normal","invisible")[i%4]
            truth = i%4 if state=="visible" else -1
            base = dict(actual=-1,forced=1,yes=False,type_ok=True,logits=[1.,2.,0.,0.],blank=3.)
            changed = dict(base,actual=0,forced=0,yes=True,logits=[4.,2.,0.,0.])
            views.append(dict(group=str(i),product=str(i//4),panel="dev1",subset=state,truth=truth,
                  cue=0,keys=[4]*4,tie=False,angle=.1,gap=i/48,maximum=2*i/48,preference=[1,0,0,0],
                  yes_letter="A",cue_letter="C",empty_letter="D",
                  responses=dict(unit=base,angle=base,permuted_gap=changed,gap=changed)))
        r = audit.score(views,100,42)
        self.assertEqual(r["gap_minus_unit"]["old_wrong"]["rates"]["cue_vs_truth"][0],3.)
        self.assertEqual(r["gap_minus_unit"]["old_true"]["counts"]["truth_actual"],[0,12,12,0])
        self.assertEqual(r["gap_minus_permuted_gap"]["normal"]["rates"]["named"],[0.,0.,0.])
        self.assertEqual(r["gap_minus_unit"]["visible_empty_D"]["n"],24)
        json.dumps(r,allow_nan=False)

    def test_adjustment(self):
        x,z = np.random.default_rng(87).normal(size=(2,48))
        z += 2*x
        result = audit.slopes(np.column_stack((x,z,4*x-2*z)),np.arange(48)%12,250,123)
        self.assertAlmostEqual(result["adjusted"]["value"],.4)
        self.assertAlmostEqual(result["adjusted"]["lo"],.4)
        self.assertIsNone(audit.slopes([(1,1,0)]*2,["a","b"],8,11)["raw"]["value"])

    @unittest.skipUnless(os.environ.get("W2_CACHE_TEST")=="1","read only locked tune inputs")
    def test_locked_batch(self):
        import torch
        from lt import learn, reliability_gate
        from lt.evidence import Comparison
        from lt.host import Adapter, slot_info
        from lt.routes import Routes
        from lt.routes_map_extract import load
        from lt.worker import optimizer
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"],"")
        plan = audit.read(audit.PLAN)
        path = Path(plan["jobs"][0]["init"])
        self.assertEqual(audit.digest(path),audit.A2)
        state = torch.load(path,map_location="cpu",weights_only=False)
        model = Comparison(Adapter("m512"),"w1_shape_q_local")
        model.base.load_state_dict(state["weights"])
        opt,_ = optimizer(model,.001)
        initial = dict(step=0,weights=model.state_dict(),opt=opt.state_dict())
        self.assertEqual(audit.weights(initial,state["weights"]),learn.model_hash(model))
        path = Path(os.environ["LT_ROOT"])/"manifests/tune.jsonl"
        self.assertEqual(audit.digest(path),audit.TUNE)
        rows = audit.load_manifest(path,audit.FIELDS,[])[0][:8]
        pairs = [Routes(load(r["view_id"],r["image_sha256"])[0],
                 [load(r["support_view_ids"][0],r["support_sha256s"][0])[0]]) for r in rows]
        for k in audit.BUDGETS:
            for train in (True,False):
                records = {}
                for job in plan["jobs"]:
                    if job["k"]!=k:
                        continue
                    c = dict(plan["common"],**job,ref_k=[16],slots=[0],side=448)
                    if not train:
                        c["action"]="eval"
                    mode = c["w2"]["mode"]
                    slots = [learn.inputs(pair,"wide",k,c)[-1] for pair in pairs]
                    if train:
                        reliability_gate.assign(slots,list(range(8)),0,mode)
                    records[mode] = slot_info(slots)
                audit.consistency(records,k,train)
                for i,q in enumerate(records["gap"]):
                    z = audit.replay(rows[i],pairs[i],q,k)
                    self.assertEqual(z["score_error"],0)
                    self.assertFalse(z["indices_changed"])
                    json.dumps(z)
