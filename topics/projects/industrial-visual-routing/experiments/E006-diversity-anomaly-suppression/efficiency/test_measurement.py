"""CPU-only schedule, health, time ledger and shape accounting checks."""
from collections import Counter
import itertools
import unittest

import torch
import measure
import timing_health
import worker_eff
import dispatch_eff
import timed
import review
from cost import Shapes, estimate
from common_eff import ARM, U, TIMER, load, hashfile
from matrix import BUDGET, CORES, PARTS, REJECT, ROUTE, THERMAL, FIXED, job, grid


class Schedule(unittest.TestCase):
    def test_final_placement(self):
        from unittest.mock import patch
        from collections import defaultdict
        f = dispatch_eff.final_placement
        t = [(2,dict(spec=job(ARM[-1],"main",[16]))),(3,dict(spec=job(ARM[2],"main",[0,1])))]
        history=defaultdict(list)
        for index,s in t:
            m=s["spec"]["labels"][1]
            for n in s["spec"]["lengths"]:
                history[m,"main",n].append(dict(card=index,status="rejected",reason="instant"))
        self.assertEqual(f("main",t,history),t)
        for v in history.values():
            v.append(dict(v[0]))
        self.assertEqual(f("segments",t,history),t)
        with patch.object(dispatch_eff,"snapshot",return_value=dict(pids=[5],memory=1)):
            self.assertEqual(f("main",t,history),t)
        with patch.object(dispatch_eff,"snapshot",return_value=dict(pids=[],memory=0)):
            new = f("main",t,history)
            self.assertEqual([i for i,s in new],[3,2])
            self.assertEqual([s for i,s in new],[s for i,s in t])
            self.assertEqual(f("main",t[:1],history),new[:1])

    def test_full_grid(self):
        totals = Counter()
        table = load(TIMER)
        for spec in grid():
            suite = spec["name"].split("-")[0]
            seq = list(measure.schedule(spec,table))
            rows = []
            for task,item,phase,j,order,warm,n,a in seq:
                rows.append(dict(task=task,job=spec["name"],id=item["id"],sha=item["sha"],source=item["source"],
                                 phase=phase,iteration=j,order=order,warm=warm,fixed=n,arm=a))
                totals[suite,bool(n),warm] += 1
            self.assertEqual(timing_health.verify_order(spec,rows,suite,table["real"]),spec["lengths"])
            self.assertRaises(AssertionError,timing_health.verify_order,spec,rows[:-1],suite,table["real"])
            rows[0],rows[1] = rows[1],rows[0]
            self.assertRaises(AssertionError,timing_health.verify_order,spec,rows,suite,table["real"])
        self.assertEqual(totals,{("main",False,True):160,("main",False,False):1600,
                                 ("main",True,True):960,("main",True,False):4800,
                                 ("segments",False,True):80,("segments",False,False):800})
        self.assertEqual(sum(totals.values()),8400)
        self.assertEqual(sum(len(i["lengths"]) for i in grid()),20)
        self.assertEqual(len(set(itertools.chain.from_iterable(CORES.values()))),24)
        print("frozen matrix",totals)

    def test_partial_repeat(self):
        for n in FIXED:
            spec = job(ARM[1], "main", [n])
            self.assertEqual(spec["predictions"],480 if n else 440)
            self.assertEqual(len(spec["protocols"]),2)
        self.assertRaises(AssertionError,job,ARM[1],"main",[8])
        self.assertRaises(AssertionError,job,ARM[1],"segments",[1])
        self.assertRaises(AssertionError,job,ARM[1],"main",[16,16])

    def test_occupancy(self):
        for bit in (8,32,64,128,232,232|4):
            self.assertIn("instant",review.flags([dict(pids=[2],reasons=bit)],2))
        self.assertFalse(review.flags([dict(pids=[2],reasons=4)],2))
        self.assertFalse(review.flags([dict(pids=[2],reasons=1028)],2))
        for initial in ([],[2,3],[3]):
            self.assertIn("occupancy",review.flags([dict(pids=[2],initial_pids=initial,reasons=0)],2))
        self.assertIn("occupancy",review.flags([dict(pids=[2,3],reasons=0)],2))
        self.assertEqual(REJECT,232)
        self.assertEqual(BUDGET["extra_attempts"],2)

    def test_reconciliation(self):
        names = ("start prepare_a tap_on_a tap_on_b vision_a vision_b tap_off_a tap_off_b prepare_b "
                 "online_a features_a features_b bank_transfer_a bank_transfer_b merger_search_a merger_search_b "
                 "patch_search_a patch_search_b risk_a risk_b single_a single_b online_b prefill_a routing_a routing_b "
                 "prefill_b projection_a projection_b first candidates last end")
        clk = measure.Clock(False)
        clk.wall = {k:i*1_000_000 for i,k in enumerate(names.split())}
        parts = timed.parts(clk)
        self.assertEqual(sum(parts[k] for k in PARTS), len(names.split())-1)
        self.assertEqual(parts["lm"],2.)
        self.assertEqual(parts["routing"],16.)
        self.assertEqual(parts["score"]+parts["decode"],parts["step1_to_end"])
        self.assertEqual(parts["decode"],2.)
        self.assertEqual(parts["features"],3.)

    def test_dispatch(self):
        with torch.inference_mode():
            a = torch.zeros(3,8)
            w = torch.zeros(8,5)
            with Shapes() as backend:
                _ = a @ w
                backend.scope = "linear"
                _ = torch.nn.functional.linear(a,w.T)
                backend.scope = "conv"
                _ = torch.nn.functional.conv3d(torch.zeros(1,3,2,2,2),torch.zeros(8,3,2,2,2))
                backend.scope = "prefill"
                q = torch.zeros(1,2,4,8,dtype=torch.bfloat16)
                _ = torch.nn.functional.scaled_dot_product_attention(q,q,q)
            self.assertEqual(backend.costs,dict(other=240,linear=240,conv=384,prefill_attn=1024))
        d, c = estimate(613,0,False), estimate(229,32,True)
        self.assertEqual(d["prepare"],c["prepare"])
        self.assertGreater(d["prefill"],c["prefill"])
        self.assertEqual(c["patch_search"], 2*2304*73728*1280*3)
        self.assertEqual(d["projection"],2*613*3584*152064)
        self.assertFalse(torch.cuda.is_initialized())

    def test_native_raw_receipts(self):
        for dep in ("assets.json", "native.json", "replay.json", "historical.json"):
            rec = load(U/dep)
            self.assertEqual(rec["experiment_id"],"E006")
            self.assertEqual(rec["phase"],"efficiency")
            for script in rec.get("scripts",[rec.get("script")]):
                if script:
                    self.assertEqual(hashfile(script["path"]),script["sha256"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
