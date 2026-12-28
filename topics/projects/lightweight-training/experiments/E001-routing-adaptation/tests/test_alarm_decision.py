"""CPU controls for a frozen two-order alarm and literal downstream answers."""
import os
from pathlib import Path
import unittest

import numpy as np

from lt import alarm_decision as ad


class AlarmDecision(unittest.TestCase):
    def test_quantiles_and_ties(self):
        x=np.arange(480.)
        w=np.ones((1,len(x)),int)
        for pct,index in ((5,455),(10,431)):
            cut,frac=ad.cuts(x,w,pct)
            self.assertEqual(cut[0],x[index])
            self.assertEqual(frac[0],0)
        y=np.minimum(x,446)
        cut,_=ad.cuts(y,w,5)
        self.assertEqual((y>cut[0]).sum(),0)
        self.assertEqual((y==cut[0]).sum(),34)

    def test_frequency_weighted_roc(self):
        y=np.array([2.,3.,3.,4.])
        w=np.array([[1,1,1,1],[5,4,3,0],[0,8,7,1]])
        for pct in (5,10):
            cut,fraction=ad.cuts(y,w,pct)
            for n,b,f in zip(w,cut,fraction,strict=True):
                repeated=np.repeat(y,n)
                self.assertEqual(b,sorted(repeated,reverse=True)[len(repeated)*pct//100])
                self.assertAlmostEqual((repeated>b).mean()+f*(repeated==b).mean(),pct/100)

    def test_literal_gate_and_unique(self):
        row=dict(visibility="visible",questions={})
        records={}
        for field in ad.FIELDS[:3]:
            order=["Yes","No"] if field=="vis" else ["truth","other",ad.NONE]
            ids=dict(zip("ABC",order))
            row["questions"][field]=dict(question_id=field,option_ids=ids,semantic_answer=order[0])
            records[field]=dict(pred="B" if field=="vis" else "A",option_order=order,
                                logits=[0,2] if field=="vis" else [2,2,0])
        result=ad.literal(row,records)
        self.assertTrue(result["attrs"])
        self.assertFalse(result["three"] or result["unique_attrs"] or result["alarm"])
        records["loc"].update(pred="?",logits=[2,1,1])
        self.assertFalse(ad.literal(row,records)["loc"])

    def test_same_object_two_orders(self):
        q=dict(question_id="a",option_ids={"A":"No","B":"Yes"},answer="B",semantic_answer="Yes",prompt="q\nA. No\nB. Yes")
        a=dict(group_id="g",view_id="v",questions={"vis":q},visibility="visible",mask_pixels=1)
        b=dict(a,questions={"vis":dict(q,question_id="b",option_ids={"A":"Yes","B":"No"},answer="A",prompt="q\nA. Yes\nB. No")})
        p=dict(pred="B",question_id="a",option_order=["No","Yes"],logits=[0.,4.])
        r=dict(pred="B",question_id="b",option_order=["Yes","No"],logits=[1.,3.])
        item=ad.cs.aligned([a],[b],{"a":p},{"b":r})[0]
        self.assertEqual(item["mean_margin"],1.)
        self.assertFalse(item["reverse_ok"])
        with self.assertRaises(ValueError):
            ad.cs.aligned([a],[dict(b,group_id="different")],{"a":p},{"b":r})

    def test_gate_does_not_rewrite_literal_answers(self):
        # The model said No but spontaneously answered both attribute questions correctly.
        row=dict(visibility="visible",tiny=False,original_items=dict(alarm=False,loc=True,attrs=True,three=False),
                 reverse_items=dict(alarm=True,loc=False,attrs=False,three=False))
        rows=[row]
        from unittest.mock import patch
        def collection():
            return {(mode,target,metric):point.item()
                    for (mode,target,subset,metric),point,_ in
                    ad.evaluate(rows,None,None,np.ones((1,1)),None,None,{})}
        with patch.object(ad,"plans",return_value=[("original","raw",None),("mean","10%",np.ones((1,1),bool)),
                                                  ("mean","5%",np.zeros((1,1),bool))]):
            v=collection()
        self.assertEqual(v["original","raw","loc"],1)
        self.assertEqual(v["original","raw","alarm"],0)
        self.assertEqual(v["mean","10%","attrs"],1)
        self.assertEqual(v["mean","10%","three"],0)
        self.assertEqual(v["mean","5%","loc"],0)

    @unittest.skipUnless(os.getenv("ALARM_PANEL_TEST")=="1","optional frozen menus with mock predictions")
    def test_frozen_panels(self):
        panels=ad.cs.load_panels(Path(os.environ["LT_ROOT"])/"manifests",ad.CAL|ad.DEV,1,[])
        for name in ad.DEVS:
            ad.fo.validate_menus(panels[name],panels[name+"_rev"])
        data={}
        for arm,shift in (("a",0),("b",2)):
            vis={}; predictions={}
            for name,rows in panels.items():
                vis[name]={}
                for row in rows:
                    for field in ad.FIELDS[:3]:
                        if field not in row["questions"]:
                            continue
                        q=row["questions"][field]
                        qid=q["question_id"]
                        order=[q["option_ids"][k] for k in q["letters"]]
                        if field=="vis":
                            margin=shift+(0 if name in ad.CAL else (1 if row["visibility"]=="visible" else 0))
                            scores=[margin if key=="Yes" else 0 for key in order]
                        else:
                            scores=[int(key==q["semantic_answer"]) for key in order]
                        p=dict(question_id=qid,option_order=order,logits=scores,pred=q["letters"][np.argmax(scores)])
                        predictions[qid]=p
                        if field=="vis":
                            vis[name][qid]=p
            data[arm]=ad.align(panels,vis,predictions)
        tables=ad.analyze(panels,data,[("shift","a","b")],int(os.getenv("ALARM_DRAWS","20")),20261228)
        for r in tables["thresholds"]:
            self.assertEqual(r["cal_ties"],480)
            self.assertEqual(r["cal_alarm"],0)
        for r in tables["paired"]:
            if r["target"] in ("5%","10%"):
                self.assertEqual((r["delta"],r["lo"],r["hi"]),(0,0,0))
            if r["subset"]=="visible" and r["metric"]=="attrs" and r["target"]=="10%":
                self.assertEqual(r["before"],1)
            if r["metric"]=="alarm" and r["target"]=="zero" and r["subset"]=="normal":
                self.assertEqual(r["delta"],1)
            if r["metric"]=="alarm" and r["target"]=="10%" and r["subset"]=="normal":
                self.assertEqual((r["minus_zero"],r["minus_zero_lo"],r["minus_zero_hi"]),(-1,-1,-1))
        for r in tables["roc"]:
            if r["subset"]=="normal" and r["metric"]=="alarm" and r["arm"]=="a":
                self.assertAlmostEqual(r["value"],.05 if r["target"]=="dev_roc_5%" else .1)


if __name__=="__main__":
    unittest.main()
