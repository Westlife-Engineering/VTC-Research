"""CPU fixtures for the shared extra-prefill routes. No weights or inference."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from e002 import inc_attend as att, inc_attend_check as check
from e002.features import attention_cells


def uniform(length=1208, options=False):
    spans = SimpleNamespace(stem=torch.arange(1178,1181),
                            options=torch.arange(1182,1186) if options else torch.empty(0,dtype=torch.long))
    packed = SimpleNamespace(pred_row=length-1, stem_rows=spans.stem, option_rows=spans.options,
                             ref_rows=torch.arange(15,591), query_rows=torch.arange(593,1169))
    rows = [length-1, *spans.stem.tolist(), *spans.options.tolist()]
    probs = torch.zeros(28, len(rows), 2, length)
    for i,last in enumerate(rows):
        probs[:,i,:,:last+1] = 1/(last+1)
    return probs, packed, spans


class AttentionTests(unittest.TestCase):
    def test_frozen_reader_and_two_boundaries(self):
        probs, packed, spans = uniform(options=True)
        rows = [1207, 1178, 1179, 1180, 1182, 1183, 1184, 1185]
        def attention(x, positions):
            self.assertIs(x, packed)
            self.assertEqual(positions.tolist(), rows)
            return probs
        rec = att.capture(SimpleNamespace(attention=attention), packed, dict(question_id="a"), {}, "fp")
        check.validate_taps(rec,1208,spans)
        self.assertTrue(torch.equal(rec["stem"], probs[:,1:4].mean((1,2))))
        rec["pred"][6,593+11] = 1
        rec["pred"][21,593+9] = 1
        rec["pred"][7,593+106] = .1
        rec["pred"][20,593+555] = .2
        rec["pred"][7:21,15+2] = 1
        rec["stem"][12,593+77] = .5
        dev = torch.zeros(576)
        actual = att.orders(rec, dev)
        self.assertEqual(actual, check.rankings(rec,dev))
        self.assertEqual(actual[att.ARMS[0]], attention_cells(rec)["order"])
        self.assertEqual(actual[att.ARMS[0]][:4],[555,106,0,1])
        self.assertEqual(actual[att.ARMS[1]], actual[att.ARMS[0]][:24])
        self.assertEqual(actual[att.ARMS[2]][:3],[77,0,1])
        self.assertEqual(actual[att.ARMS[3]][:3],[0,1,2])
        self.assertEqual([len(v) for v in actual.values()],[72,24,24,24])

    def test_equal_product_tie_and_nonfinite(self):
        raw = dict(stem=torch.ones(28,1208),pred=torch.ones(28,1208),query_rows=torch.arange(593,1169))
        dev = torch.arange(576,dtype=torch.float)
        actual = att.orders(raw, dev)
        self.assertEqual(actual,check.rankings(raw,dev))
        self.assertEqual(actual[att.ARMS[3]][:4],[287,288,286,289])
        raw["pred"][12,803] = torch.nan
        for fn in (att.orders,check.rankings):
            with self.assertRaises(ValueError):
                fn(raw,dev)

    def test_invalid_rows_or_mass(self):
        probs, packed, spans = uniform()
        rec = att.capture(SimpleNamespace(attention=lambda *_:probs),packed,dict(question_id="q"),{},"fp")
        check.validate_taps(rec,1208,spans)
        with self.assertRaisesRegex(ValueError,"reader"):
            check.validate_taps(dict(rec,query_rows=rec["query_rows"]-1),1208,spans)
        rec["mass"]["stem"]["qry_raw"][0] += .1
        with self.assertRaisesRegex(ValueError,"mass"):
            check.validate_taps(rec,1208,spans)

    def test_coordinates(self):
        for n,k in ((16,72),(64,24),(576,576)):
            cells = torch.arange(0,576,576//k)
            anchors,pos = check.positions(n,cells,56)
            self.assertEqual(tuple(pos.shape),(3,1,56+n+k))
            self.assertEqual(pos[:,0,17+n].tolist(),[41]*3)
            self.assertEqual(pos[:,0,18+n].tolist(),[41,41+int(cells[1])//24,41+int(cells[1])%24])
            self.assertEqual(pos[:,0,-1].tolist(),[103]*3)
            self.assertEqual(len(anchors),n)

    def test_one_shared_prefill_reuse_and_resume(self):
        probs, packed, spans = uniform()
        ref = torch.arange(576).view(-1,1).float()
        x = dict(z=ref.clone(),dev=torch.zeros(8,576))
        pools = {n*n:att.pool_reference(ref,(24,24),n,n) for n in (4,8)}
        ids = torch.arange(1208)[None]
        pos = check.positions(576,torch.arange(576),56)[1]
        lm = SimpleNamespace(template=lambda _:None,ids_for=lambda *_:ids,positions=lambda *_:pos)
        host = SimpleNamespace(lm=lm,device="cpu")
        origin = dict(row_hashes=att.native.identity((ref,ref.flatten().long(),x["z"],ref.flatten().long(),{})),
                      template_sha256=att.tensor_digest(ids),pos_sha256=att.tensor_digest(pos))
        base = {("full.full","q"):dict(selection=origin)}
        for arm,n in zip(att.BASES,(16,64)):
            base[arm,"q"] = dict(selection=dict(row_hashes=list(map(att.tensor_digest,pools[n]))))
        packed.pos = pos
        q = dict(question_id="q",body="body")
        def answer(lm, comp, q, sel, *_):
            return dict(selection=sel,answer=dict(decode_ok=True,steps=1),input=dict(length=144))
        with tempfile.TemporaryDirectory() as tmp, patch.object(att.native,"assemble",return_value=packed), \
                patch.object(att,"answer_record",side_effect=answer) as generate, \
                patch.object(lm,"attention",return_value=probs,create=True) as read:
            ledger = att.Ledger("fixture",run=Path(tmp))
            store = att.Store(Path(tmp)/"answers/attend.jsonl")
            args = (host,q,ref,pools,x,{},base,store)
            att.evaluate(*args,{},"fp",ledger,False)
            prior = {tuple(r["key"]):r for r in store.all()}
            self.assertEqual(len(prior),4)
            self.assertEqual({a["reused_from"] for a in prior.values() if "reused_from" in a},{att.ARMS[1]})
            att.evaluate(*args,prior,"fp",ledger,False)
            self.assertEqual((read.call_count,generate.call_count),(1,2))
            with self.assertRaisesRegex(ValueError,"stale attention"):
                att.evaluate(*args,prior,"wrong",ledger,False)
