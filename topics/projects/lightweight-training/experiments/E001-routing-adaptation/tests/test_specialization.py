import csv
import json
import os
from pathlib import Path
import unittest

import numpy as np

from lt import specialization as s


class Specialization(unittest.TestCase):
    def test_grid(self):
        g = s.grid()
        self.assertEqual((len(g),sum(n.startswith("A3-") for n in g)),(24,15))
        self.assertEqual(g["A3-dev16-64-global"],(64,"global",16))
        self.assertEqual(g["A2-low-wide16-384"],(16,"wide",16))
        self.assertEqual(g["A2-dev-stratified-384"],(64,"mixed",64))
        self.assertEqual(len(set(g.values())),24)
        self.assertEqual(s.MIX["wideMix"][1:],s.MIX["mixed"][1:])
        j = s.jobs()
        for t,m,b in g.values():
            tag = "A2-"+s.A2[t,m] if (t,m) in s.A2 else f"A3-{t}-{m}"
            self.assertEqual(j[tag]["routes"],list(s.MIX.get(m,(m,))))
            self.assertEqual(j[tag]["k"],t)

    def test_interactions(self):
        keys = [(*cell,r) for cell in s.grid().values() for r in s.ROUTES]
        plan = s.contrasts(keys)
        self.assertEqual(len(keys),96)
        a = plan["route_interaction","16","wide-wideMix","64","wide-div"]
        self.assertEqual([keys[i] for i in a],[(16,m,64,n) for m in ("wide","wideMix") for n in ("wide","div")])
        b = plan["budget_interaction","16-64","wide","16-64","div"]
        self.assertEqual([keys[i] for i in b],[(t,"wide",v,"div") for t in s.BUDGETS for v in s.BUDGETS])
        self.assertTrue(all(len(ids)==len(set(ids)) in (2,4) for ids in plan.values()))

    def test_rescues(self):
        y = np.array([[1,0],[0,1],[1,0],[0,0],[1,0]])
        strict = np.array([[1,1],[0,1],[1,0],[0,0],[0,1]],bool)
        actual = np.array([[1,1],[0,1],[1,0],[0,0],[1,0]],bool)
        r = s.movement(y,strict,actual)
        self.assertEqual([r[n] for n in ("gain","loss","gain_both_unique","gain_unique_switch",
                                        "loss_unique_switch","gain_only_vis")],[3,1,1,1,1,1])

    def test_pool_sources(self):
        idx = [y*16+x for y in range(0,16,4) for x in range(0,16,4)]
        slot = dict(idx=idx,meta=dict(name="pool",k=16,hw=[16,16]),feature_sha256="00"*32,
                    sources=[[i+16*y+x for y in range(4) for x in range(4)] for i in idx])
        s.slot(slot,"pool",16)
        slot["sources"][2][4] -= 1
        with self.assertRaises(ValueError):
            s.slot(slot,"pool",16)

    def test_alarm_vs_tie(self):
        qs,pred = {},{}
        for n in s.FIELDS:
            opts = ["Yes","No"] if n=="vis" else ["a","b","no-visible-defect"]
            qs[n] = dict(question_id=n,letters=list("ABC"[:len(opts)]),option_ids=dict(zip("ABC",opts)),
                         target=0,answer="A")
            pred[n] = dict(pred="A",option_order=opts,logits=[2.,1.] if n=="vis" else [1.,1.,0.])
        row = dict(visibility="visible",questions=qs)
        y = s.observation(row,pred)
        self.assertTrue(y["joint_concrete"] and y["singles"] and not y["joint_strict"])
        self.assertEqual(y["joint_fractional"],.25)
        pred["type"].update(pred="C",logits=[1.,0.,2.])
        pred["loc"].update(pred="C",logits=[1.,0.,2.])
        z = s.observation(row,pred)
        self.assertTrue(z["joint_strict"] and not z["singles"])

    @unittest.skipUnless(os.environ.get("A2_SPECIALIZATION_TEST")=="1","registered A2 controls")
    def test_anchors(self):
        rows,arms,meta = s.load(Path(os.environ["LT_ROOT"]),None)
        self.assertEqual((len(arms),len(meta["training"]),len(meta["evals"])),(36,5,9))
        tables = s.summarize(rows,arms,2000,20261228)
        json.dumps([meta,tables],allow_nan=False)
        lookup = {(a["t"],a["train"],a["b"]):a["adapter"] for a in meta["evals"]}
        baseline = {}
        for suffix in ("low","cross"):
            with (s.EXP/"results"/f"exposure_{suffix}.csv").open() as f:
                for r in csv.DictReader(f):
                    baseline[r["panel"],r["adapter"],r["route"]] = r
        compared = 0
        for entry in tables["levels"]:
            panel,subset,metric = (entry[n] for n in ("panel","subset","metric"))
            if panel=="pooled":
                continue
            ad = lookup[entry["train_k"],entry["train"],entry["deploy_k"]]
            prev = baseline[panel,ad,entry["route"]]
            if metric=="auroc":
                self.assertAlmostEqual(float(prev["auc_vs_"+subset]),entry["value"],6)
            elif metric=="vis_alarm" or metric in ("singles","joint_concrete","type_hit","loc_hit"):
                field = "vis_alarm" if subset!="visible" else dict(vis_alarm="vis_accuracy",
                    type_hit="type_accuracy",loc_hit="loc_accuracy",singles="singles_accuracy",
                    joint_concrete="type_loc_concrete")[metric]
                self.assertAlmostEqual(int(prev[subset+"_"+field]),entry["value"]*entry["n"])
            else:
                continue
            compared += 1
        self.assertEqual(compared,720)
        def primary(r):
            return (r["train_k"],r["train"],r["deploy_k"],r["panel"])==("64","wide-mixed","64","pooled")
        selected = {(r["metric"],r["route"]):r for r in tables["effects"] if primary(r)
                    and r["subset"] in ("visible","both")}
        for metric in ("singles","joint_strict"):
            y = selected[metric,"wide"]
            self.assertEqual((y["up"],y["down"]),(7,6))
        for route,expected in (("wide",[.02753,.01017,.04590]),("wide-div",[.00846,-.00753,.02590])):
            a = selected["auroc",route]
            np.testing.assert_allclose([a[f] for f in ("value","lo","hi")],expected,atol=.0000051)
        y = next(r for r in tables["singles"] if primary(r) and r["route"]=="wide")
        self.assertEqual((y["gain_both_unique"],y["loss_both_unique"]),(3,4))
