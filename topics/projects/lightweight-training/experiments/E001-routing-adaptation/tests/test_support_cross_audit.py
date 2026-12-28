from copy import deepcopy
from pathlib import Path
from unittest import TestCase

import numpy as np
import torch

from lt import support_cross_audit as audit
from lt.host import slot_info, tensor_hash
from lt.learn import inputs
from lt.routes import Routes


class SupportInputs(TestCase):
    def setUp(self):
        gen = torch.Generator().manual_seed(505)
        def sample():
            return dict(hw=(16,16), z=torch.randn(256,12,generator=gen).bfloat16(),
                        h16=torch.randn(256,4,20,generator=gen).bfloat16())
        self.q, self.ref = sample(), sample()
        routes = Routes(self.q,[self.ref])
        self.slots, self.query = {}, None
        for name in audit.ROUTES:
            s,q = inputs(routes,name,16,dict(action="eval",feature="map",ref_k=[16]))
            q["adapted"] = q["z"]+1
            self.slots[name], packet = slot_info([s,q])
            if self.query is None:
                self.query = packet
            self.assertEqual(packet,self.query)

    def test_ledger_follows_worker_not_plan(self):
        root = Path("/home/example")
        names = audit.read(audit.PLAN)["common"]["panels"]
        manifest = {str(root/"manifests"/(p+".jsonl")): "sha" for p in sorted(names)}
        ordered = audit.ledger_order(root,names,manifest)
        self.assertEqual(ordered[:3],["cal","cal_rev","dev1"])
        self.assertNotEqual(names,ordered)
        with self.assertRaises(ValueError):
            audit.ledger_order(root,names,dict(reversed(manifest.items())))

    def test_replay(self):
        result = audit.replay(self.q,self.ref,self.query,self.slots)
        self.assertLess(result["match_quality_error"],audit.u1.TOL)
        self.assertLess(result["ring_quality_error"],audit.u1.TOL)
        self.assertNotEqual(self.slots[audit.MM]["feature_sha256"],self.slots[audit.SH]["feature_sha256"])
        self.assertNotEqual(self.slots[audit.MM]["idx"],self.slots[audit.MG]["idx"])

    def test_corrupt_slot(self):
        for route, field, src in ((audit.MG,"idx",audit.MM), (audit.GM,"feature_sha256",audit.MM),
                                  (audit.SH,"sources",audit.MM), (audit.SH,"feature_sha256",audit.MM)):
            slots = deepcopy(self.slots)
            slots[route][field] = slots[src][field]
            with self.assertRaises(ValueError):
                audit.replay(self.q,self.ref,self.query,slots)
        self.query["feature_sha256"] = tensor_hash(self.ref["z"][self.query["idx"]])
        with self.assertRaisesRegex(ValueError, "query"):
            audit.replay(self.q,self.ref,self.query,self.slots)


class SupportEffects(TestCase):
    def test_paired_interaction(self):
        scores = np.zeros((4,len(audit.ROUTES)))
        for s,x in ((audit.GG,1),(audit.MG,3),(audit.GM,4),(audit.MM,9)):
            scores[:,audit.ROUTES.index(s)] = np.arange(4)+x
        results = list(audit.summarize("p","mean","visible","margin",["a","a","b","c"],scores,100,5))
        by = {r["effect"]:r for r in results}
        self.assertEqual(by["value_grid"]["estimate"],2)
        self.assertEqual(by["value_match"]["estimate"],5)
        self.assertEqual(by["coord_match"]["estimate"],6)
        self.assertEqual(by["interaction"]["estimate"],3)
        for side in ("lo","hi"):
            self.assertAlmostEqual(by["interaction"][side],3)

    def test_auc_and_alarm_transition(self):
        a = np.zeros((4,len(audit.ROUTES)))
        a[:,audit.ROUTES.index(audit.MM)] = [1,0,0,1]
        a[:,audit.ROUTES.index(audit.GG)] = [0,0,1,1]
        def contrast(metric, positive=None):
            rows = audit.summarize("p","mean","normal",metric,["a","a","b","b"],a,50,9,positive=positive)
            return next(r for r in rows if r["effect"]=="match_grid")
        self.assertEqual(contrast("auroc",[True,True,False,False])["estimate"],.5)
        alarm = contrast("5%")
        self.assertEqual((alarm["up"],alarm["down"],alarm["estimate"]),(1,1,0))

    def test_order_and_calibration(self):
        rows = []
        for i in range(480):
            rows.append(dict(group_id=str(i), visibility="normal", original_margin=i,
                             reverse_margin=479-i, mean_margin=239.5))
        stats = list(audit.cs.threshold_table([], rows, 0, 0))
        by = {(r["mode"],r["target"]):r for r in stats}
        self.assertEqual(by["original","5%"]["threshold"],455)
        self.assertEqual(by["reverse","10%"]["cal_alarms"],48)
        self.assertEqual(by["mean","5%"]["cal_alarms"],0)

    def test_group_counts_and_matched_pairs(self):
        panels, by, pairs = {}, {}, {}
        samples = {}
        for dev in audit.DEVS:
            rows = []
            for state, other, delta in (("visible","normal",2),("normal","visible",0),("invisible","",0)):
                vid = dev+state
                rows.append(dict(visibility=state, view_id=vid, mate_view_id=dev+other, category=dev,
                                 camera="C1", support_view_ids=["ref"], pair_id="p",
                                 questions={"vis":{"prompt":"same"}}))
                samples[vid] = dict(original_margin=delta+1, reverse_margin=delta-1, mean_margin=delta,
                                    original="Yes", reverse="No", original_ok=delta>0, reverse_ok=delta==0,
                                    tiny=delta>0)
            panels[dev], panels[dev+"_pair"] = rows, rows[:2]
        cuts = [dict(route=s, mode=mode, target=t, threshold=0. if t=="zero" else 2.)
                for s in audit.ROUTES for mode in audit.cs.ORDERS for t in ("zero","5%","10%")]
        for s in audit.ROUTES:
            by[s] = pairs[s] = samples
        output = {(r["subset"],r["metric"]):r for r in audit.outcomes(panels,by,pairs,cuts,10,0)
                  if r["panel"]=="pooled" and r["mode"]=="mean" and r["effect"]==audit.MM}
        self.assertEqual(output["tiny","5%"]["count"],0)
        self.assertEqual(output["tiny","zero"]["count"],2)
        self.assertEqual(output["matched","rank"]["estimate"],1)
        self.assertEqual(output["matched","margin_gap"]["n"],2)
        self.assertEqual(output["matched","four_ok"]["count"],0)
        self.assertEqual(output["both","auroc"]["estimate"],1)
