"""CPU-only, synthetic causal checks for D6.3."""
from types import SimpleNamespace
import unittest

import torch

from e002 import inc_readers as r, inc_readers_check as audit
from e002.config import IMAGE_TOKEN, VISION_END, VISION_START


def template():
    ids = [0]*14+[VISION_START]+[IMAGE_TOKEN]*576+[VISION_END, VISION_START]
    ids += [IMAGE_TOKEN]*576+[VISION_END]+[0]*38
    return SimpleNamespace(input_ids=torch.tensor([ids]), embeds=torch.zeros(1,656,8), pred_row=655,
                           ref_rows=torch.arange(15,591), query_rows=torch.arange(593,617),
                           stem_rows=torch.arange(630,646), index=(torch.arange(15,591),593+torch.arange(24)*2),
                           pos=audit.positions(torch.arange(576),torch.arange(24)*2))


def tensors():
    rng = torch.Generator().manual_seed(190)
    return [torch.randn(1,h,n,8,generator=rng) for h,n in ((4,65),(2,656),(2,656))]


class ReaderTests(unittest.TestCase):
    def test_layout(self):
        p = template()
        self.assertEqual(r.layout(p,range(0,48,2)),audit.LAYOUT)
        p.input_ids[0,592] = VISION_END
        with self.assertRaises(AssertionError):
            r.layout(p,range(0,48,2))
        p = template()
        p.query_rows += 1
        with self.assertRaises(AssertionError):
            r.layout(p,range(0,48,2))

    def test_roles_and_causality(self):
        q,k,v = tensors()
        keep = r.columns("cpu")
        self.assertEqual(keep.tolist(),audit.THIN)
        valid = torch.zeros(656,dtype=torch.bool)
        valid[:15] = valid[591:] = True
        valid[15:591].view(24,24)[::3,::3] = True
        logits = q@k.repeat_interleave(2,1).transpose(2,3)*.31
        future = torch.arange(656) > torch.arange(591,656)[:,None]
        for arm in r.ARMS:
            out, changes = r.mix(r.kv.suffix_sdpa,arm,keep,q,k,v,2,.31)
            use = torch.tensor([arm[i]=="1" for i in [0]*2+[1]*24+[2]*39])
            mask = future | (~valid[None,:] & ~use[:,None])
            gold = logits.masked_fill(mask,-torch.inf).softmax(-1)@v.repeat_interleave(2,1)
            torch.testing.assert_close(out,gold.transpose(1,2))
            self.assertTrue(torch.equal(changes[0],use))
            self.assertTrue(torch.equal(changes[1],~use))
            altered = v.clone()
            altered[:,:,617:] += 200
            alt,_ = r.mix(r.kv.suffix_sdpa,arm,keep,q,k,altered,2,.31)
            self.assertTrue(torch.equal(out[:,:26],alt[:,:26]))
            self.assertFalse(torch.equal(out[:,26:],alt[:,26:]))

    def test_tracked_prefill_and_dense_decode(self):
        q,k,v = tensors()
        pack = template()
        kv, orig = r.kv, r.kv.suffix_sdpa
        table, name = kv.engine.ALL_ATTENTION_FUNCTIONS, kv.engine.ATTENTION_NAME
        class Text(torch.nn.Module):
            def forward(self, **kw):
                self.inputs = kw
                return kw["past_key_values"]
        lm = SimpleNamespace(text=Text())
        cache = dict(data=[(k[:,:,:591], v[:,:,:591])]*28,prefix=["a","b"],full_hash="x")
        with r.readers(lm,pack,cache,"010") as trace:
            track = lm.text(inputs_embeds=pack.embeds,position_ids=pack.pos,use_cache=True)
            self.assertTrue(torch.equal(lm.text.inputs["position_ids"],pack.pos[:,:,591:]))
            for idx in range(28):
                key,val = track.update(k[:,:,591:],v[:,:,591:],idx)
                mod = SimpleNamespace(layer_idx=idx,num_key_value_groups=2)
                table[name](mod,q,key,val,scaling=.31)
            lm.text(inputs_embeds=pack.embeds[:,:1],past_key_values=track,use_cache=True)
            for idx in range(28):
                key,val = track.update(k[:,:,:1],v[:,:,:1],idx)
                self.assertEqual(key.size(2),657)
        self.assertEqual(audit.check_trace("010",trace,2),[56,672,1092])
        with self.assertRaises(AssertionError):
            audit.check_trace("011",trace,2)
        self.assertIs(kv.suffix_sdpa,orig)
        with self.assertRaises(RuntimeError):
            with r.readers(lm,pack,cache,"111"):
                raise RuntimeError()
        self.assertIs(kv.suffix_sdpa,orig)
        self.assertIs(table[name],kv.engine._attention)
        self.assertFalse(lm.text._forward_pre_hooks)

    def test_replay_is_first_step_only(self):
        a = dict(text="Yes", first_token=9454, library_token=9454, bf16_tie=False, ids=[9454])
        new = dict(arm="000", pair_id="p", role="visible", question_id="q", margin=1.,
                   scores={"Yes":-.3,"No":-1.3}, answer=a)
        old = dict(new, arm="kv24.thin", answer=dict(a,text="Yes.",ids=[9454,13]))
        self.assertEqual(audit.recheck(new,old)["ids_changed"],1)
        with self.assertRaises(AssertionError):
            audit.recheck(new,dict(old,answer=dict(a,first_token=2753)))
        with self.assertRaises(AssertionError):
            audit.recheck(new,dict(old,scores={"Yes":-.3000001,"No":-1.3000001}))
