"""J8 invariants without a checkpoint or a writable run."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from e002 import inc_label_inputs as data, inc_label_grid as worker, inc_label_grid_check as check
from e002.questions import body, TYPE_OPTIONS, NONE


def question(truth="QS"):
    menu = dict(zip("ABCDEFGHI",TYPE_OPTIONS))
    return dict(product="g",camera="C1",question_id="v::type",kind="type",stem="stem",prefix="p",
                max_new_tokens=8,truth_semantic=truth,truth_letter="X",body=body("type",menu),
                options={k:TYPE_OPTIONS[v] for k,v in menu.items()},prompt="p\n"+body("type",menu),menu=menu)


class LabelGrid(unittest.TestCase):
    def test_donor_remaps_truth_and_not_item(self):
        donor = question("HS")
        for code in TYPE_OPTIONS:
            q = question(code)
            out = data.common(q,donor)
            self.assertEqual(out["base"]["body"],donor["body"])
            for v in out.values():
                self.assertEqual(v["menu"][v["truth_letter"]],code)
                self.assertEqual(v["question_id"],q["question_id"])
            self.assertEqual(out["shift"]["menu"]["A"],donor["menu"]["B"])
            self.assertEqual(out["shift"]["menu"]["I"],donor["menu"]["A"])
            self.assertEqual(q["truth_letter"],"X")
        with self.assertRaises(ValueError):
            data.common(q,dict(donor,camera="C2"))

    def test_disjoint_routes(self):
        z = torch.arange(576).reshape(-1,1).to(torch.bfloat16)
        cells = list(range(0,576,24))
        rows = worker.routes(-z,z,cells)
        for a,(r,i,q,j,s) in rows.items():
            self.assertEqual([len(r),len(q)],[576 if a[0]=="D" else 64,576 if a[1]=="D" else 24])
            self.assertTrue(torch.equal(q,z[j]))
            self.assertEqual(j.tolist(),cells if a[1]=="S" else list(range(576)))
            self.assertEqual(r[0,0],-25 if a[0]=="S" else 0)
            self.assertEqual(s,dict(query_cells=j.tolist(),ref_anchors=i.tolist()))
        with self.assertRaises(ValueError):
            worker.routes(z,z,cells[::-1])

    def test_positions(self):
        for model in ("ad","qwen"):
            width = 676 if model=="ad" else 576
            with patch.object(check,"template",return_value=("ids",width,105,15,42)):
                for arm,length in zip(data.ARMS,[1257,745,705,193]):
                    s,inp = check.layout(None,model,question(),arm,list(range(24)))
                    self.assertEqual(inp["length"],length)
                    self.assertEqual(s["endpoint"],304 if model=="ad" else 152)
                    self.assertEqual(inp["query_index"],"all" if arm[1]=="D" else list(range(17+width,41+width)))

    def test_first_eligible(self):
        q = data.common(question(),question())
        qs = {v+"::type":q for v in ("x","v")}
        pairs = [dict(pair_id=v,normal=dict(view_id=v)) for v in ("x","v")]
        r = dict(body_sha256=data.body_hash(q["base"]),truth_letter=q["base"]["truth_letter"],asked_id="v::type")
        old = {("SS","base","v::type"):(r,{}),("SS","base","x::type"):(dict(r,body_sha256="wrong"),{})}
        self.assertEqual(data.first_replays(pairs,qs,old),{("SS","base"):"v"})
        r["truth_letter"] = "X"
        with self.assertRaises(ValueError):
            data.first_replays(pairs,qs,old)

    def test_normal_and_conditional_score(self):
        menu = question()["menu"]
        z = dict(menu=menu,scores={k:float(v=="QS") for k,v in menu.items()},pred="I",
                 correct=True,invalid=False,tie=False,changed_tie=False,library=ord("I")-33)
        a = check.semantic(z,"QS")
        z["scores"]["I"] = 12.
        b = check.semantic(z,"QS")
        self.assertEqual(b["actual"],NONE)
        self.assertEqual(b["rank1"],1)
        self.assertEqual(b["gate"],-11.)
        self.assertAlmostEqual(sum(np.exp(b["logp_"+k]) for k in TYPE_OPTIONS if k!=NONE),1.)
        self.assertEqual(a["logp_QS"],b["logp_QS"])
        z["scores"]["A"] = 1.
        self.assertEqual(check.semantic(z,"QS")["rank1"],0)

    def test_replay_requires_full_answer(self):
        q = data.common(question(),question())["base"] | dict(pair_id="a")
        key = ("SS","base",q["question_id"])
        old = dict(q,body_sha256=data.body_hash(q),asked_id=q["question_id"],answer=dict(decode_ok=True,steps=1))
        with patch.object(worker,"endpoint"),patch.object(worker,"same",return_value=True),patch.object(
                worker,"answer_record",return_value=dict(old,margin=0.,answer=dict(old["answer"],text="B"))):
            with self.assertRaises(ValueError):
                worker.record(None,None,q,key,{},"qwen",{key:(dict(old,margin=0.),{})},
                              {("SS","base"):"a"},SimpleNamespace())


if __name__=="__main__":
    unittest.main()
