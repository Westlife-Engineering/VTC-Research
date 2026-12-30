"""B9 synthetic binary records. No tokenizer files, model, data or GPU."""
from collections import Counter
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from e002 import inc_gram as worker, inc_gram_check as check
from e002.config import EOS, NO, YES
from e002.runlog import tensor_digest


class GramRecords(unittest.TestCase):
    def setUp(self):
        self.q = dict(pair_id="p", view_id="v", role="visible", product="x", camera="C1", kind="binary",
                      question_id="v::binary", truth_letter="Yes", truth_semantic="Yes", area_bin="tiny",
                      menu={}, body="?", max_new_tokens=4, prefix="pre", small_batch=False, defect_code="QS")
        self.lm = SimpleNamespace(prefix="pre", template=lambda x:x, ids_for=lambda *args:1, positions=lambda *args:2,
                                  tok=SimpleNamespace(decode=lambda ids,skip_special_tokens:"Yes."))
        self.host = SimpleNamespace(lm=self.lm, device="cpu")
        self.ref = torch.ones(16,3).bfloat16()
        self.values = {a:torch.full((12,3),i,dtype=torch.bfloat16) for a,i in zip("agdhe",(0,1,2,1,2))}
        hashes = {a:tensor_digest(x) for a,x in self.values.items()}
        cells = list(range(12))
        anchors = worker.design.POOL
        rows = [tensor_digest(self.ref),tensor_digest(torch.tensor(anchors)),hashes["a"],tensor_digest(torch.tensor(cells))]
        self.packet = dict(view_id="v", support="R2", model="qwen", row_hashes=rows, ref="r", arms=hashes,
                           ref_anchors=anchors, query_cells=cells, sha="packet", row_sha="source")
        selection = dict(row_hashes=rows, support="R2", support_view_id="r", comparison="absent", query_cells=cells,
                         ref_anchors=anchors, pos_sha256="p", template_sha256="t", embeds_sha256=hashes["a"], endpoint=41)
        ans = dict(ids=[YES,13,EOS[0]], text="Yes.", steps=3, first_token=YES, library_token=NO,
                   decode_ok=True, decode_first=42, stop="eos", bf16_tie=True, first_in_candidates=True,
                   top=[[YES,NO,2,3,4],[10.,10.,4.,2.,1.]])
        scores = {"Yes":math.log(.6),"No":math.log(.4)}
        self.old = dict(self.q, selection=selection, asked_id="v::binary", body_sha256=check.sha(b"?"),
                        input=dict(rows_ref=16,rows_query=12), scores=scores, margin=scores["Yes"]-scores["No"],
                        answer=ans)
        self.counts, self.rows = Counter(), {}

    def process(self, first=True, drift=False):
        def pack(host,q,ids,pos,inp,info):
            return None, dict(self.old["selection"], **info, embeds_sha256=info["row_hashes"][2])
        def answer(lm,packed,q,sel,arm,support):
            row = {k:self.old[k] for k in worker.KEEP}
            if drift:
                row["margin"] += 1
            return dict(row, selection=sel, support=support, seconds=.1, variant=arm)
        def put(key,r):
            self.rows[key[0]] = dict(r, key=list(key), status="passed")
        with patch.object(worker, "packed_input", pack), patch.object(worker, "answer_record", answer):
            worker.process(self.host, self.q, self.packet, self.old, self.ref, self.values, first, "fp",
                           SimpleNamespace(add=self.counts.update), SimpleNamespace(put=put))

    def verify(self, first=True):
        prior = {}
        with patch.object(check.mlp, "packet", return_value=(self.old["input"],"t","p",41)):
            for a in "agdhe":
                row = self.rows[a]
                z = check.check(row,self.packet,self.old,prior,self.lm,self.q,a,first,"fp")
                self.assertEqual((z["pred"],z["strict"],z["period"],z["library"]),("Yes",None,"Yes","No"))
                prior[a] = row

    def test_replay_then_exact_alias(self):
        self.process()
        self.verify()
        self.assertEqual(self.counts, Counter(records=5,replay=1,new=2,alias=2,generations=3,generated_tokens=9))
        self.assertEqual([self.rows[a]["alias"] for a in "agdhe"],[None,None,None,"g","d"])

    def test_same_answers_different_inputs(self):
        self.values["h"] = self.values["h"]+1.5
        self.packet["arms"]["h"] = tensor_digest(self.values["h"])
        self.process(False)
        self.verify(False)
        self.assertEqual(self.counts, Counter(records=5,reuse=1,new=3,alias=1,generations=3,generated_tokens=9))
        self.assertIsNone(self.rows["h"]["alias"])

    def test_provenance(self):
        self.process()
        row = self.rows["h"]
        for change in (dict(alias="d"), dict(seed=42), dict(origin="new"), dict(seconds=.1), dict(fingerprint="bad"),
                       dict(source_sha256="other"), dict(packet_sha256="other"), dict(margin=0),
                       dict(selection=dict(row["selection"],embeds_sha256="0"*64)),
                       dict(selection=dict(row["selection"],pos_sha256="moved"))):
            self.rows["h"] = dict(row, **change)
            with self.assertRaises(ValueError):
                self.verify()
        self.rows["h"] = row
        with self.assertRaises(ValueError):
            self.verify(False)

    def test_worker_stops_on_replay_or_physical_drift(self):
        with self.assertRaisesRegex(ValueError, "M7 replay"):
            self.process(drift=True)
        self.values["a"][1,1] = 1
        with self.assertRaisesRegex(ValueError, "device row"):
            self.process(False)
