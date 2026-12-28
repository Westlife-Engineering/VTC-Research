"""VS4 post-registration scorer: synthetic controls and optional historical replay only."""
from pathlib import Path
import os
import unittest

import numpy as np

from lt import network_tune as nt


def grid():
    return {(k,a,t,r):0. for k in nt.KS for a in nt.ARCH for t in ("warm",*nt.ROUTES) for r in nt.ROUTES}


def row():
    fields = {"vis":(["No","Yes"],"B",[1,3]),"type":(["HS","BX",nt.NONE],"A",[4,3,5]),
              "loc":(["UL",nt.NONE,"LL"],"A",[5,1,2]),"binding":(["a","b"],"B",[1,3])}
    qs,ps = {},{}
    for f,(options,target,logits) in fields.items():
        qs[f] = dict(question_id=f,answer=target,option_ids=dict(zip("ABC",options)))
        ps[f] = dict(pred="ABC"[np.argmax(logits)],option_order=options,logits=logits)
    return dict(questions=qs,visibility="visible"),ps


class Tune(unittest.TestCase):
    def test_scope(self):
        self.assertEqual(len(nt.expected()),16)
        self.assertEqual(len(set(nt.expected())-set(nt.REUSED)),12)
        self.assertEqual(set(nt.BASE),set(nt.nr.expected(nt.ARCH)))
        self.assertEqual(nt.expected()["VS4-dev-16-t320-wide"],(16,"t320","wide"))
        self.assertEqual(len(grid()),48)

    def test_location_accounting(self):
        r,p = row()
        for pred,logits,active in (("B",[4,5,1],"unique_blank"),("A",[5,0,5],"tied_hit"),
                                   ("invalid",[5,0,2],"unique_invalid")):
            p["loc"].update(pred=pred,logits=logits)
            self.assertEqual(nt.observe(r,p)[active],1)

    def test_interaction(self):
        data = grid()
        for arch,vals in (("m512",[1,3,4,10]),("t320",[3,4,8,11])):
            for (t,r),v in zip([("div","div"),("div","wide"),("wide","div"),("wide","wide")],vals):
                data[16,arch,t,r] = v
        data[16,"t320","warm","div"] = 1
        for k,v in data.items():
            data[k] = np.array([v]*2)
        terms = dict(nt.contrasts(data))
        def diff(name,k="16",ref="m512"):
            left,right = terms["t320",ref,k,name]
            return (right-left)[0]
        self.assertEqual(diff("diagonal"),-1)
        self.assertEqual(diff("diagonal_change"),0)
        self.assertEqual(diff("fixed_wide"),-3)
        self.assertEqual(diff("fixed_div"),-1)
        self.assertEqual(diff("interaction"),-2)
        self.assertEqual(diff("interaction"),diff("train_at_wide")-diff("train_at_div"))
        self.assertEqual(diff("interaction","16-64"),-2)
        self.assertEqual(diff("diagonal",ref=""),8)

    def test_heterogeneous_paired(self):
        rows = [dict(category=str(i),visibility=v) for i in range(24)
                for v in ("visible","visible","normal","invisible")*2]
        obs = {}
        for k in grid():
            one = []
            for i,r in enumerate(rows+rows):
                active = int(k==(16,"t320","wide","wide") and i==0)
                item = {j:active for j in nt.nr.OUTCOMES["visible"]}
                one.append(dict(**item,vis_score=float(active),loc_blank=0,unique_blank=0,
                                unique_invalid=0,tied_hit=0,invalid=0))
            obs[k] = one
        out = nt.analyze(dict(dev1=rows,dev2=rows),obs,64,42)
        self.assertEqual(len(out["primary"]),48)
        self.assertEqual(len(out["counts"]),48*16*3)
        loc = next(r for r in out["primary"] if r["effect"]=="diagonal" and r["metric"]=="loc_hit"
                   and r["panel"]=="pooled")
        self.assertEqual((loc["up"],loc["down"],loc["delta"]),(1,0,1/192))
        self.assertLessEqual(loc["lo"],loc["delta"])
        self.assertGreater(loc["hi"],loc["delta"])
        self.assertTrue(all(r["value"]==.5 for r in out["counts"] if r["metric"]=="auc" and r["panel"]=="dev2"))

    @unittest.skipUnless(os.environ.get("LT_VS4_HISTORY")=="1","optional historical endpoints")
    def test_history(self):
        root,exp = (Path(os.environ[k]) for k in ("LT_ROOT","LT_EXP"))
        parts,obs,meta = nt.collect(root,exp,[],history_only=True)
        self.assertEqual((len(obs),len(meta["training"])),(24,4))
        old = nt.analyze(parts,obs,2000,20261228,warm=True)
        nt.historical(exp,old["effects"],2000,20261228)
        numbers = {r["metric"]:round(192*r["delta"]) for r in old["effects"]
                   if (r["panel"],r["adapter"],r["reference"],r["k"],r["subset"])==
                      ("pooled","t320","m512","16","visible")}
        self.assertEqual((numbers["loc_hit"],numbers["loc_strict"]),(-17,-1))
        print("Historical location diagnostic",numbers)
