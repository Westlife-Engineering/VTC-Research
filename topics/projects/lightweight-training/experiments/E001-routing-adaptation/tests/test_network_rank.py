"""Synthetic VS3 tests and an opt-in replay of A1 and VS1 only."""
from copy import deepcopy
import csv
import os
from pathlib import Path
import unittest

import numpy as np

from lt import network_rank as rank


def example():
    fields = {"vis":(["No","Yes"],"B",[1,3]), "type":(["HS","BX",rank.NONE],"A",[4,3,5]),
              "loc":(["UL",rank.NONE,"LL"],"A",[5,1,2]), "binding":(["a","b"],"B",[1,3])}
    q,p = {},{}
    for f,(menu,target,logits) in fields.items():
        q[f] = dict(question_id=f,answer=target,option_ids=dict(zip("ABC",menu)))
        p[f] = dict(pred="ABC"[np.argmax(logits)],option_order=menu,logits=logits)
    return dict(questions=q,visibility="visible"),p


def keyset():
    return [(k,a,r) for a in rank.NETWORKS for k in (16,64) for r in rank.ROUTES[k]]


def synthetic():
    rows = [dict(category=c,visibility=v) for c in ("p0","p1","p2") for v in ("visible","normal","invisible")]
    data = {}
    for k,a,r in keyset():
        out = []
        for i,row in enumerate(rows):
            activate = k==16 and a=="t320" and r=="wide" and i==0
            event = {col:int(activate) for col in rank.OUTCOMES["visible"]}
            out.append(dict(**event,vis_score=float(activate),invalid=0))
        data[k,a,r] = out
    return rows,data


class Rank(unittest.TestCase):
    def test_cells(self):
        self.assertEqual(len(rank.expected()),10)
        self.assertEqual(len(keyset()),55)
        self.assertEqual(rank.expected()["VS3-16-t320"],(16,"t320"))
        self.assertEqual(rank.expected()["VS1-64-none"],(64,"none"))
        self.assertNotIn((16,"t320","full"),keyset())

    def test_greedy_and_unique(self):
        row,p = example()
        obs = rank.observation(row,p)
        self.assertEqual((obs["singles"],obs["joint_strict"],obs["type_hit"],obs["loc_hit"]),(0,1,0,1))
        self.assertEqual((obs["vis_score"],obs["vis_alarm"]),(2,1))
        p["type"].update(pred="A",logits=[4,4,3])
        obs = rank.observation(row,p)
        self.assertEqual((obs["singles"],obs["joint_strict"]),(1,0))
        p["vis"]["pred"] = "invalid"
        obs = rank.observation(row,p)
        self.assertEqual((obs["singles"],obs["vis_alarm"],obs["invalid"]),(0,0,1))
        row["visibility"] = "normal"
        self.assertNotIn("joint_strict",rank.observation(row,p))

    def test_contrast_signs(self):
        cells = {key:0. for key in keyset()}
        for k,a,w,d in [(16,"t320",.2,.6),(64,"t320",.4,.3),(16,"m512",.5,.2),(64,"m512",.6,.4)]:
            cells[k,a,"wide"] = w
            cells[k,a,"div"] = d
        cells[16,"none","wide"] = .1
        effects = dict(rank.contrasts(cells))
        self.assertEqual(len(effects),25+4*3*(5+3+4)+(5+3+4))
        def diff(kind,a,ref,k,base="div"):
            x,y = effects[kind,a,ref,k,"wide",base]
            return y-x
        self.assertAlmostEqual(diff("architecture","t320","m512","16"),-.7)
        self.assertAlmostEqual(diff("architecture","t320","m512","64"),-.1)
        self.assertAlmostEqual(diff("architecture_budget","t320","m512","16-64"),-.6)
        self.assertAlmostEqual(diff("adaptation","m512","none","16"),.2)
        self.assertAlmostEqual(diff("route_budget","t320","","16-64"),-.5)
        self.assertTrue(all(k=="64" for (_,_,_,k,r,b) in effects if "full" in (r,b)))

    def test_joint_product_draws_and_ties(self):
        rows,data = synthetic()
        tab,contr = rank.summaries("mock",rows,data,128,42)
        get = lambda key: next(x for x in tab if (x["k"],x["adapter"],x["route"])==key)
        self.assertEqual(get((64,"m128","full"))["kq"],256)
        self.assertAlmostEqual(get((16,"t320","wide"))["auc_both"],(1+.5+.5)/3)
        self.assertAlmostEqual(get((64,"t320","wide"))["auc_normal"],.5)
        for metric in ("singles","auc"):
            subset = "visible" if metric=="singles" else "visible_vs_both"
            item, = [x for x in contr if x["effect"]=="architecture_budget" and x["base"]=="div"
                     and x["adapter"]=="t320" and x["metric"]==metric and x["subset"]==subset]
            self.assertEqual(item["products"],3)
            self.assertEqual(item["up"],1 if metric=="singles" else None)
            self.assertAlmostEqual(item["delta"],1/3 if metric=="singles" else 1/6)
            self.assertLess(item["lo"],item["delta"])
            self.assertGreater(item["hi"],item["delta"])
        # Copy every t320 response into m512. Every architecture interaction and
        # interval must vanish, including AUROC under repeated product clusters.
        for k,net,r in list(data):
            if net=="t320":
                data[k,"m512",r] = deepcopy(data[k,net,r])
        _,contr = rank.summaries("mock",rows,data,32,42)
        for x in contr:
            if x["adapter"]=="t320" and x["reference"]=="m512":
                self.assertEqual((x["delta"],x["lo"],x["hi"]),(0.,0.,0.))
        data.pop((16,"m512","div"))
        with self.assertRaises(ValueError):
            rank.summaries("mock",rows,data,32,42)

    def test_pooled(self):
        rows,data = synthetic()
        extra = deepcopy(data)
        extra[16,"t320","wide"][0].update(singles=0)
        tables = rank.summarize({"dev1":rows,"dev2":rows},{k:v+extra[k] for k,v in data.items()},32,42)
        self.assertEqual({k:len(v) for k,v in tables.items()},dict(counts=165,primary=108,effects=6516))
        cols = [v for v in tables["primary"] if v["metric"]=="singles" and v["k"]=="16-64"]
        self.assertEqual([v["panel"] for v in cols],["dev1","dev2","pooled"])
        self.assertEqual([v["products"] for v in cols],[3,3,3])
        np.testing.assert_allclose([v["delta"] for v in cols],[1/3,0,1/6])
        self.assertEqual((cols[-1]["up"],cols[-1]["down"]),(1,0))
        self.assertTrue(all(x["adapter"]=="t320" and x["reference"]=="m512" and x["base"]=="div"
                            for x in tables["primary"]))

    def test_warm_mismatch(self):
        proofs = {a:dict(inputs="same",environment="one",configuration="plan",source="src",weights=a)
                  for a in rank.PARAMS}
        proofs["m512"].update(weights=rank.vs.rs.WEIGHTS,checkpoint=rank.vs.rs.INIT)
        rank.check_training(proofs)
        for k in ("inputs","environment","configuration","source","weights"):
            change = deepcopy(proofs)
            change["t320"][k] = "m128"
            with self.assertRaises(ValueError):
                rank.check_training(change)

    def test_hash(self):
        entries = {("a",2):[1],("b",5):[3]}
        self.assertEqual(rank.trace_hash(entries),rank.trace_hash(dict(reversed(list(entries.items())))))
        self.assertNotEqual(rank.trace_hash(entries),rank.trace_hash({**entries,("a",2):[4]}))


@unittest.skipUnless(os.environ.get("LT_VS3_HISTORY")=="1","opt-in A1 and registered VS1")
class Historical(unittest.TestCase):
    def setUp(self):
        self.root,self.exp = Path(os.environ["LT_ROOT"]),Path(os.environ["LT_EXP"])

    def test_full_warm(self):
        plans = [rank.read(self.exp/"configs"/f"{name}.json") for name in ("vs1","vs3")]
        init = {j["adapter"]:Path(j["init"]) for plan in plans for j in plan["jobs"] if "init" in j}
        rows = rank.warm_manifest(self.root)
        train = {a:rank.training(self.root,self.exp,a,path,rows) for a,path in init.items()}
        rank.check_training(train)
        print("A1 aligned inputs",train["m512"]["inputs"])

    def test_baselines(self):
        old,_ = rank.history(self.root)
        paths = [self.root/"runs"/r["run_id"] for r in old.values()]
        networks = ("none","m512")
        panels,data,meta = rank.collect(self.root,self.exp,paths[::-1],networks)
        self.assertEqual((len(data),len(meta["runs"])),(22,4))
        self.assertEqual(meta["trace"]["query"]["n"],4224)
        summary = rank.summarize(panels,data,32,42,networks)
        with (self.exp/"results/selector_shared.csv").open() as f:
            baseline = list(csv.DictReader(f))
        self.assertEqual(len(baseline),44)
        for raw in baseline:
            point, = [p for p in summary["counts"] if p["panel"]==raw["panel"] and
                      p["adapter"]==raw["adapter"] and p["route"]==raw["route"]
                      and p["kq"]==int(raw["kq_min"])]
            for before,after in [("visible_singles_accuracy","singles"),("visible_loc_accuracy","loc_hit"),
                    ("normal_vis_alarm","normal_alarm"),("invisible_vis_alarm","invisible_alarm"),
                    ("visible_vis_accuracy","visible_alarm"),("visible_type_accuracy","type_hit")]:
                self.assertEqual(point[after],int(raw[before]))
            for n in ("normal","invisible","both"):
                self.assertAlmostEqual(point["auc_"+n],float(raw["auc_vs_"+n]),delta=1e-7)
        self.assertEqual(meta["definitions"],rank.definitions({"source_dir":self.exp},True))
        print("VS1 identities",meta["trace"])


if __name__=="__main__":
    unittest.main()
