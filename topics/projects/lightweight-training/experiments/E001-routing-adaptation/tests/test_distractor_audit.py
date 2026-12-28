from copy import deepcopy
import os
from pathlib import Path
import unittest

import numpy as np

from lt import distractor_audit as qa


def answer(q,correct):
    z=[0.]*len(q["letters"])
    choice=q["target"] if correct else (q["target"]+1)%len(z)
    z[choice]=2.
    return dict(option_order=[q["option_ids"][l] for l in q["letters"]],pred=q["letters"][choice],logits=z)


class DistractorAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows,cls.expected=qa.questions(Path(os.environ["LT_ROOT"]),[])

    def test_identity_and_metadata(self):
        self.assertEqual(len(self.expected),3072)
        row=next(r for r in self.rows if r["visibility"]=="visible")
        items=deepcopy(row["items"])
        items[2][2]["question_id"]=items[0][2]["question_id"]
        with self.assertRaisesRegex(ValueError,"identity"):
            qa.verify(row,items)
        items=deepcopy(row["items"])
        items[2]=(items[2][0],"loc",items[2][2])
        with self.assertRaisesRegex(ValueError,"order"):
            qa.verify(row,items)

    def test_only_wrong_choices_move(self):
        for row in self.rows:
            items=row["items"]
            for i in range(2):
                q,c,w,s=(items[k+i][2] for k in range(0,8,2))
                self.assertEqual(q["answer"],c["answer"])
                self.assertEqual(q["answer"],w["answer"])
                self.assertNotEqual(q["answer"],s["answer"])
                self.assertEqual(c["prompt"]==w["prompt"],row["visibility"]!="visible")
                self.assertNotEqual(c["question_id"],w["question_id"])

    def test_ties_and_empty(self):
        row=next(r for r in self.rows if r["visibility"]=="visible")
        q=row["items"][1][2]
        p=answer(q,True)
        p["logits"]=[3. if v==qa.NONE else 1. for v in p["option_order"]]
        p["pred"]=q["letters"][p["option_order"].index(qa.NONE)]
        m,a=qa.response(q,p)
        self.assertFalse(m["actual"] or m["alarm"] or m["unique"] or a["untied"])
        self.assertEqual((m["credit"],m["margin"],m["specific_margin"]),(.25,-2.,0.))
        self.assertTrue(m["tie"])
        self.assertFalse(m["all_tie"])

    def test_gain_survival(self):
        result=qa.training(np.array([1.,0.,1.]),np.array([1.,1.,0.]),
                           np.array([0.,0.,0.]),np.array([1.,1.,1.]),True)
        np.testing.assert_array_equal(result["interaction"],[-1,0,-2])
        self.assertEqual(result["up_still_right"].sum(),2)
        self.assertEqual(result["up_still_gain"].sum(),1)

    def test_full_synthetic_ledger(self):
        arms={}
        for name in {n for pair in qa.CONTRASTS for n in pair}:
            arms[name]={q["question_id"]:answer(q,name=="original384" and v=="original")
                        for r in self.rows for v,_,q in r["items"]}
        out=qa.tables(self.rows,arms,10,5)
        def matching(panel,version):
            return next(r for r in out["training"] if r["arm"]=="original384" and r["base_arm"]=="repeat384"
                        and r["panel"]==panel and r["version"]==version and r["state"]=="visible"
                        and r["metric"]=="actual" and r["field"]=="type_loc")
        r=matching("pooled","concrete")
        self.assertEqual((r["original_delta"],r["delta"],r["interaction"],r["interaction_hi"]),(1,0,-1,-1))
        self.assertEqual((r["original_up"],r["up_still_right"]),(192,0))
        self.assertEqual(matching("dev1","original")["n"],96)
        self.assertFalse(any(r["state"]!="visible" and r["metric"]=="specific" for r in out["arm"]))
