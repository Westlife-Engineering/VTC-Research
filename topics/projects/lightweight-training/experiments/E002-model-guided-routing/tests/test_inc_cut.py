"""Synthetic direct-read controls, physical indexing and negative tests. No model or CUDA."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from e002 import inc_cut as cut, inc_cut_check as audit
from e002.config import NO


def profile(model):
    ids, pos = audit.expected_inputs(model)
    n = ids.shape[1]
    stem = torch.arange(n-21,n-5)
    raw = torch.rand(7,n, generator=torch.Generator().manual_seed(48))
    raw[:, n-21:] = 0
    p = raw / raw.sum(1, keepdim=True)
    data = dict(ids=ids, pos=pos, stem_rows=stem, pred=p, last=p, stem=p)
    width = cut.WIDTH[model]
    old = dict(question_id="x::binary", pred_row=n-1, kind="binary", ref_rows=torch.arange(15,15+width),
               query_rows=torch.arange(17+width,17+2*width), pred=p.repeat(4,1), stem=p.repeat(4,1))
    return data, old


class CutTests(unittest.TestCase):
    def test_match_reduces_loss(self):
        x = np.random.default_rng(88).exponential(size=(7,576))
        target = list(range(72))
        groups = cut.controls(x, target, "seed")
        self.assertEqual(groups, cut.controls(x, target, "seed"))
        self.assertFalse(set(target) & set(groups["mass"]))
        self.assertEqual(len(set(groups["mass"])), 72)
        def objective(y):
            return np.square(x[:,y].sum(1)/x[:,target].sum(1)-1).sum()
        self.assertLess(objective(groups["mass"]), objective(groups["random"]))
        self.assertTrue(cut.contrast(x, target, groups["mass"])["matched"])

    def test_unattainable_mass_kept_as_gap(self):
        x = np.ones((7,576))
        x[:,:72] = 5.
        target = list(range(72))
        quality = cut.contrast(x, target, cut.controls(x,target,"seed")["mass"])
        self.assertFalse(quality["matched"])
        self.assertAlmostEqual(quality["layer_l1_rel"], .8)
        self.assertEqual(quality["attainable_total"], [504.,504.])
        with self.assertRaises(ValueError):
            cut.match(x, target, target)

    def test_profile_and_positions(self):
        for model in ("qwen","ad"):
            data, old = profile(model)
            read = audit.verify_profile(data,model,old,"x::binary")
            self.assertEqual(read["last"], [read["stem"][-1]])
            self.assertEqual([len(read[k]) for k in cut.READERS], [1,1,16])
            self.assertEqual(int(data["pos"].max())+1, 104 if model=="qwen" else 256)
            data["pos"][0,0,17] += 1
            with self.assertRaisesRegex(ValueError, "position"):
                audit.verify_profile(data,model,old,"x::binary")

    def test_effect_sign(self):
        self.assertEqual(audit.effects(dict(loss=-1), dict(loss=3)),
                         dict(loss_D=4,loss_C=1,loss_N=-1,loss_V=3))

    def test_controls_across_slots(self):
        target = list(range(72))
        for model, count in (("qwen",21),("ad",33)):
            data,_ = profile(model)
            rows = {k:(cells,cols,stats) for k,cells,cols,stats in cut.selections(model,data,target,"seed")}
            self.assertEqual(len(rows), count)
            for reader in cut.READERS:
                for slot in cut.RAW:
                    cells,cols,_ = rows[reader,slot,"target"]
                    self.assertEqual(cells, target)
                    start = 15 if slot=="ref_raw" else 17+cut.WIDTH[model]
                    self.assertEqual(cols, [i+start for i in cells])
                if model == "ad":
                    for slot in cut.CMP:
                        a,b = [rows[reader,slot,k][0] for k in ("half_a","half_b")]
                        self.assertEqual((len(a),len(b),len(set(a+b))), (50,50,100))

    def test_synthetic_records_and_tampering(self):
        for model in ("ad","qwen"):
            with tempfile.TemporaryDirectory() as folder:
                self.simulate(model, Path(folder))

    def simulate(self, model, root):
        data, old = profile(model)
        q = dict(view_id="x", question_id="x::binary", kind="binary", body="toy", role="normal", camera="C1",
                 pair_id="p", product="x", area_bin="normal", defect_code="OK", truth_letter="No",truth_semantic="No",
                 small_batch=False)
        parent = dict(q, key=[cut.BASE[model],"base","x::binary"], body_sha256=hashlib.sha256(b"toy").hexdigest(),
                      input={"test":1}, scores=dict(Yes=-.69314718056, No=-.69314718056), margin=0.,
                      answer=dict(first_token=NO, library_token=NO, text="No.", ids=[NO], steps=1, decode_ok=True,
                                  bf16_tie=False, first_in_candidates=True))
        target = list(range(72))
        control = dict(key=["q16-global","base","x::binary"],
                       selection=dict(query_cells=target,order=target,signal="q16-global"))
        packed = SimpleNamespace(pos=data["pos"], stem_rows=data["stem_rows"], input_ids=data["ids"],
                                 pred_row=old["pred_row"], embeds=torch.zeros(1,10,4))
        host = SimpleNamespace(lm=SimpleNamespace(), device="cpu")
        def answer(lm, packed, q, sel, variant, support, block):
            lm.last_block = {k: [.99, .02] for k in block.layers} if len(block.key_cols) else {}
            return dict({k:v for k,v in parent.items() if k != "key"}, variant=variant,support=support,selection=sel)
        (root/"profiles").mkdir()
        store = cut.Store(root/"answers/cut.jsonl")
        with patch.object(cut,"baseline_attention",return_value=(data,"old")), patch.object(cut,"answer_record",answer):
            cut.evaluate(host,packed,q,parent,control,model,root,root,"ref","seed",store,
                         SimpleNamespace(add=lambda **kw: None),"fingerprint")
        rows = {tuple(r["arm"].split(".")[1:]):r for r in store.all()}
        args = [model,q,{"resized_sha256":"seed"},"ref",parent,control,data,old,{"parent_attention_sha":"old"}]
        audit.validate_group(rows,*args)
        for key in ("reader_rows","source_rows","pre_mass"):
            damaged = deepcopy(rows)
            damaged["last","query_raw","target"]["selection"][key][0] += 1
            with self.assertRaises(ValueError):
                audit.validate_group(damaged,*args)
        damaged = deepcopy(rows)
        damaged["pred","ref_raw","mass"]["selection"]["match"]["total_rel"] = 4.
        with self.assertRaisesRegex(ValueError,"residual"):
            audit.validate_group(damaged,*args)
        both = dict(normal=dict(view_id="x"),visible=dict(view_id="v",area_bin="tiny"),pair_id="p",product="x",camera="C1")
        result = audit.paired_effects([both],{"x::binary":rows,"v::binary":rows},model,{})
        self.assertEqual(result["groups"]["pred.query_raw"]["all"]["target_minus_mass"]["loss_D"]["zero"], 1)
        json.dumps(result, allow_nan=False)
