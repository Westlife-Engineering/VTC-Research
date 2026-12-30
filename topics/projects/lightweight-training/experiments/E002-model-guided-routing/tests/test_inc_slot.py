"""Synthetic L7 tests with no model, tokenizer, GPU or experiment directory."""
import copy
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from e002 import inc_ablate, inc_ablate_check, inc_slot, inc_slot_check
from e002.config import IMAGE_TOKEN, VISION_END, VISION_START
from e002.lm import LM, Spans
from e002.runlog import tensor_digest


class SlotTests(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(17)
        def rows(n):
            return torch.randn(n,8,generator=rng).bfloat16()
        self.feats = dict(ref=dict(z=rows(576)),qry=dict(z=rows(576)),cmp_ref=rows(100),cmp_qry=rows(100))
        self.scores = torch.arange(576)%31
        self.data = inc_slot.routes(self.feats,self.scores,"ref","query")
        self.expected = inc_ablate_check.selectors(self.scores,"ref","query")
        block = [VISION_START]+[IMAGE_TOKEN]*676+[VISION_END]
        self.ids = torch.tensor([[0]*14+block+block+[3,4,5,6]])
        text = self.ids.numel()-1352
        self.template = tensor_digest(self.ids),text,1,0
        self.pos = inc_ablate_check.positions(list(range(676)),list(range(676)),text)
        lm = object.__new__(LM)
        lm.device = torch.device("cpu")
        lm.vl = SimpleNamespace(get_input_embeddings=lambda: lambda ids: torch.zeros((*ids.shape,8),dtype=torch.bfloat16))
        lm.text_spans = lambda ids,prompt: Spans(torch.tensor([1370]),torch.tensor([],dtype=torch.long),"","","stub")
        self.host = SimpleNamespace(lm=lm)
        self.info = dict(support="R1",support_view_id="test")
        self.q = dict(body="Test",question_id="test")
        self.group = {}
        for a,data in self.data.items():
            p,s = inc_ablate.packed_input(self.host,self.q,self.ids,self.pos,data,self.info)
            nr,nq = len(p.ref_rows),len(p.query_rows)
            meta = dict(rows_ref=nr,rows_query=nq,length=p.embeds.size(1),text_tokens=text,
                        stem_tokens=1,option_tokens=0,query_index="all" if nq>=576 else p.index[1].tolist())
            self.group[a] = dict(selection=s,input=meta)

    def test_factorial_sources(self):
        self.assertEqual(len(self.group),8)
        self.assertEqual(len(inc_slot.NEW),4)
        inc_slot_check.verify_group(self.group)
        for a,(mode,bits) in inc_slot.DESIGN.items():
            nr,nq = inc_slot_check.verify_inputs(a,self.group[a],self.template,self.expected,self.info,self.group)
            r,ri,q,qi,_ = self.data[a]
            reference = self.feats["ref"]["z"]
            if mode=="h24":
                reference = reference.float().reshape(8,3,8,3,8).mean((1,3)).reshape(64,8).bfloat16()
            query = self.feats["qry"]["z"][self.expected[mode][1]]
            for bit,n,x,rows,idx in zip(bits,(nr,nq),(reference,query),(r,q),(ri,qi)):
                self.assertEqual(n,len(x)+100*int(bit))
                self.assertTrue(torch.equal(x,rows[:len(x)]))
                if bit=="1":
                    self.assertTrue(torch.equal(rows[-100:],self.feats["cmp_ref"]))
                    self.assertEqual(idx[-100:].tolist(),list(range(576,676)))

    def test_wrong_source_reordered_or_moved(self):
        a = "ad-h24-slot01"
        for field,value in (("comparison_hashes",[None,tensor_digest(self.feats["cmp_qry"])]),
                            ("pos_sha256",self.group["ad-h24-slot10"]["selection"]["pos_sha256"]),
                            ("query_cells",self.group[a]["selection"]["query_cells"][::-1]),
                            ("endpoint",123),("raw_hashes",["bad","hash"])):
            bad = copy.deepcopy(self.group)
            bad[a]["selection"][field] = value
            with self.assertRaises(ValueError):
                inc_slot_check.verify_inputs(a,bad[a],self.template,self.expected,self.info,bad)
        bad = copy.deepcopy(self.group)
        bad[a]["input"]["length"] -= 100
        with self.assertRaises(ValueError):
            inc_slot_check.verify_group(bad)

    def test_replay_after_json_roundtrip(self):
        def synthetic(lm,packed,q,sel,variant,support):
            answer = dict(ids=[1],text="yes",first_token=1,library_token=1,bf16_tie=False,
                          decode_ok=True,steps=1,top=([1],[3.]))
            return dict(selection=sel,body_sha256="test",scores={"Yes":1},input={},support=support,
                        question_id="test",truth_letter="Yes",answer=answer)
        old = {(a,"test"):json.loads(json.dumps(synthetic(None,None,None,self.group[a]["selection"],"base","R1")))
               for a in inc_slot.OLD}
        ledger = SimpleNamespace(add=lambda **kw: None)
        with patch.object(inc_slot,"answer_record",synthetic):
            def replay():
                return inc_slot.witness(self.host,self.q,self.ids,self.pos,self.data,self.info,old,ledger)
            self.assertEqual(set(replay()),set(inc_slot.OLD))
            old["ad-refcmp","test"]["scores"]["Yes"] = 0
            with self.assertRaises(ValueError):
                replay()

    def test_interaction_and_missing_locations(self):
        c = inc_slot_check.contrast(2,4,5,10)
        self.assertEqual((c["01-10"],c["11-10-01+00"]),(1,3))
        self.assertEqual(c["ref_average"]+c["query_average"],8)
        self.assertEqual(inc_slot_check.contrast(2,4,5,7)["11-10-01+00"],0)
        results = {a:{"one":{"D":1},"two":{"D":2,"location_E":4}} for a in inc_slot.DESIGN}
        batches = {"one":"expand_1","two":"expand_2"}
        output = inc_slot_check.effects(results,batches)
        self.assertTrue(all(t["n"]==1 for t in output if t["metric"]=="location_E"))
        del results["ad-slot01"]["two"]["location_E"]
        with self.assertRaises(ValueError):
            inc_slot_check.effects(results,batches)


if __name__=="__main__":
    unittest.main()
