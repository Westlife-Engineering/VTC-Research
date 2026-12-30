"""CPU-only L6 controls. Synthetic AD signals, no checkpoint or inference."""
from __future__ import annotations

import copy
import hashlib
import math
from types import SimpleNamespace
import unittest

import torch

from e002 import inc_ablate as a, inc_ablate_check as c
from e002.runlog import tensor_digest


def fake_host():
    lm = c.tokenizer()
    lm.device = torch.device("cpu")
    lm.vl = SimpleNamespace(get_input_embeddings=lambda: lambda ids: torch.zeros((*ids.shape,8),dtype=torch.bfloat16))
    return SimpleNamespace(lm=lm)


class Controls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.host = fake_host()

    def setUp(self):
        rng = torch.Generator().manual_seed(1)
        rows = lambda n: torch.randn(n,8,generator=rng).bfloat16()
        self.f = dict(ref=dict(z=rows(576)),qry=dict(z=rows(576)),cmp_ref=rows(100),cmp_qry=rows(100))
        self.d = torch.arange(576)%31
        self.r = a.routes(self.f,self.d,"r","q")
        self.cells = c.selectors(self.d,"r","q")

    def test_sources_and_lengths(self):
        self.assertEqual(set(self.r),set(a.ARMS))
        self.assertEqual(len(self.r),7)
        for name,(rv,ri,qv,qi,sel) in self.r.items():
            raw,cmp = a.ARMS[name]
            anchors,cells = self.cells[raw]
            self.assertEqual(sel["ref_anchors"],anchors)
            self.assertEqual(sel["query_cells"],cells)
            self.assertEqual(len(anchors),{"random":476,"full":576,"h24":64}[raw])
            self.assertEqual(len(cells),{"random":476,"full":576,"h24":24}[raw])
            expected = self.f["ref"]["z"][anchors]
            if raw=="h24":
                expected = self.f["ref"]["z"].float().reshape(8,3,8,3,8).mean((1,3)).reshape(64,8).bfloat16()
            self.assertTrue(torch.equal(rv[:len(anchors)],expected))
            self.assertTrue(torch.equal(qv[:len(cells)],self.f["qry"]["z"][cells]))
            extra = list(range(576,676)) if cmp!="off" else []
            self.assertEqual(ri.tolist(),anchors+extra)
            self.assertEqual(qi.tolist(),cells+extra)
            if extra:
                self.assertTrue(torch.equal(rv[-100:],self.f["cmp_ref"]))
                self.assertTrue(torch.equal(qv[-100:],self.f["cmp_"+cmp]))
        self.assertEqual(self.r["ad-rand100"][0].size(),self.r["ad-nocmp"][0].size())
        self.assertNotEqual(*self.cells["random"])

    def test_template_and_interventions(self):
        lm = self.host.lm
        for body in ("Does this look normal?", "Which side?\nA. Left\nB. Right\nAnswer with the letter."):
            ids = lm.ids_for(lm.template(body),[676]*2)
            full = list(range(676))
            pos = c.positions(full,full,ids.numel()-1352)
            self.assertEqual(pos[:,0,15+576].tolist(),[15]*3)
            self.assertEqual(pos[:,0,693+675].tolist(),[117,216,216])
            self.assertEqual(pos[:,0,1369].tolist(),[217]*3)
            info = dict(source="f",source_hash="g",support_view_id="r",support="R1")
            parent = dict(info,ref_anchors=self.cells["h24"][0],query_cells=self.cells["h24"][1])
            group = {}
            for arm,inp in self.r.items():
                q = dict(body=body)
                p,s = a.packed_input(self.host,q,ids,pos,inp,info)
                values = dict(rows_ref=len(p.ref_rows),rows_query=len(p.query_rows),length=p.embeds.size(1),
                              text_tokens=ids.numel()-1352,stem_tokens=len(p.stem_rows),option_tokens=len(p.option_rows),
                              query_index="all" if len(p.query_rows)>=576 else p.index[1].tolist())
                row = dict(arm=arm,selection=s,input=values)
                c.verify_inputs(row,lm,q,self.cells,info,parent)
                group[arm] = s
                row["selection"] = dict(s,pos_sha256=tensor_digest(p.pos+1))
                with self.assertRaises(ValueError):
                    c.verify_inputs(row,lm,q,self.cells,info,parent)
            c.verify_group(group)
            for field in ("raw_hashes","comparison_hashes"):
                broken = copy.deepcopy(group)
                broken["ad-h24-refcmp"][field] = [broken["ad-h24-refcmp"][field][0], "changed"]
                with self.assertRaises(ValueError):
                    c.verify_group(broken)

    def test_tie_and_decode(self):
        q = dict(question_id="q",kind="binary",role="normal",body="Example?",view_id="v",pair_id="p",
                 product="product",camera="camera",area_bin="normal",small_batch=False,defect_code="OK",
                 truth_letter="No",truth_semantic="No",menu={},max_new_tokens=3)
        ans = dict(ids=[9454,151645],text="Yes",first_token=9454,library_token=2753,bf16_tie=True,
                   steps=2,decode_ok=True,decode_first=161,stop="eos",first_in_candidates=True,
                   top=[[9454,2753,1,2,3],[3.,3.,2.,1.,0.]])
        row = dict(q,arm="ad-paired",key=["ad-paired","base","q"],variant="base",asked_id="q",seconds=.1,
                   support="R1",test="inc-ablate",selection=dict(endpoint=160),status="passed",
                   scores={"Yes":math.log(.51),"No":math.log(.49)},margin=math.log(.51)-math.log(.49),
                   answer=ans,body_sha256=hashlib.sha256(q["body"].encode()).hexdigest())
        self.assertFalse(c.verify_answer(row,self.host.lm,q)["correct"])
        for key,val in (("decode_first",160),("library_token",9454),("bf16_tie",False)):
            with self.assertRaises(ValueError):
                c.verify_answer(dict(row,answer=dict(ans,**{key:val})),self.host.lm,q)

    def test_inert_control_rejected(self):
        with self.assertRaises(ValueError):
            a.routes(dict(self.f,cmp_ref=self.f["cmp_qry"]),self.d,"r","q")


if __name__=="__main__":
    unittest.main()
