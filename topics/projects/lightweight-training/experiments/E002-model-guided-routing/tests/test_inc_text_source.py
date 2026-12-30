"""K7 CPU tests. No checkpoint, network, or real run directory required."""
from types import SimpleNamespace
import unittest

import torch
from transformers import DynamicCache

from e002 import inc_text_source as worker, inc_text_source_check as check
from e002 import inc_text_source_attention as ops
from e002 import lm as engine
from e002.config import VISION_END


def pack(n=114):
    ids = torch.zeros(1,n,dtype=torch.long)
    ids[0,105] = VISION_END
    return SimpleNamespace(embeds=torch.zeros(1,n,1),ref_rows=torch.arange(15,79),query_rows=torch.arange(81,105),
                           input_ids=ids,pred_row=n-1,stem_rows=torch.arange(106,108),option_rows=torch.tensor([108,110]))


class ReaderTests(unittest.TestCase):
    def test_successor_cycles_are_local_and_order_invariant(self):
        rows = []
        for camera in ("C1","C2"):
            for letter in "dbac":
                pid = camera+letter
                rows.append(dict(product="p",camera=camera,pair_id=pid,support={"R1":camera+"r"},
                                 normal=dict(group_id=pid,view_id=pid,visibility="normal"),
                                 visible=dict(group_id=pid+"v")))
        linked = worker.successors(rows)
        self.assertEqual(linked["C2d"]["pair_id"],"C2a")
        self.assertEqual(linked["C1c"]["pair_id"],"C1d")
        for p in rows:
            self.assertEqual(linked[p["pair_id"]],check.successor(SimpleNamespace(pairs=rows),p))
        rows[-1]["support"]["R1"] = "other"
        with self.assertRaises(ValueError):
            worker.successors(rows)

    def test_reader_boundaries_and_inclusive_newline(self):
        p = pack()
        b = ops.boundaries(p)
        self.assertEqual(b,[105,108,111,114])
        x = torch.arange(114).reshape(1,-1,1,1)
        y = x+1000
        for arm in ops.ARMS:
            z,c = ops.route(x,y,b,arm)
            for i in range(114):
                idx = (i-105)//3
                expected = i if i<105 or arm[idx]=="1" else i+1000
                self.assertEqual(int(z[0,i,0,0]),expected)
            ops.verify_counts([c.tolist()]*28,arm,b)
            bad = c.tolist()
            bad[1][0] += 1
            with self.assertRaises(ValueError):
                ops.verify_counts([bad]*28,arm,b)
        p.input_ids[0,105] = 0
        with self.assertRaises(ValueError):
            ops.boundaries(p)

    def test_corrupt_trace(self):
        r = dict(arm="101",bounds=[105,108,111,114],source=dict(kv=["1"*64,"2"*64]),
                 answer=dict(steps=2),trace=dict(steps=2,cache_checked=True,cache_source="1",
                 kv_diff=[[23,24]]*28,live=["3"*64,"4"*64],changed=[[[3,3,3],[0,3,0],[3,0,3]]]*28))
        check.trace_evidence(r)
        for key,bad in (("steps",1),("cache_source","0"),("changed",[[[3,3,3],[3,0,0],[0,3,3]]]*28),
                        ("kv_diff",[[24,0]]*28),("live",["2"*64,"4"*64])):
            with self.assertRaises(ValueError):
                check.trace_evidence(dict(r,trace=dict(r["trace"],**{key:bad})))

    def test_future_bit_control(self):
        rows,counts = {},{}
        for arm in ops.ARMS:
            x = torch.ones(1,114,1,1)
            _,c = ops.route(x,x+1,[105,108,111,114],arm)
            counts[arm] = c[None].expand(28,-1,-1).numpy().copy()
            rows[arm] = dict(source=dict(selection=dict(row_hashes=[]),kv=[]),trace=dict(live=[],kv_diff=[]))
        check.crosscheck(rows,counts)
        counts["001"][10,0,1] = 0
        with self.assertRaises(ValueError):
            check.crosscheck(rows,counts)


class CausalText(torch.nn.Module):
    """28-layer causal recurrence using actual BF16 SDPA and four KV heads.

    The alternative oracle directly builds the reverse set of reads using
    donor text as a starting point, selecting live columns only when requested.
    """
    def forward(self,x=None,past=None,oracle=None):
        if past is not None:
            # A decoder step appends one new text token to every layer.
            cache = [tuple(torch.cat((z,z[:,:,-1:]),2) for z in pair) for pair in past]
            return SimpleNamespace(past_key_values=DynamicCache.from_legacy_cache(cache))
        cache = []
        for i in range(28):
            mod = SimpleNamespace(layer_idx=i,is_causal=True,num_key_value_groups=7)
            q = x.repeat_interleave(7,1)
            key = x.clone()  # K is a projection, never an alias for the input.
            value = x.roll(1,-1)
            cache.append((key,value))
            attn = engine.ALL_ATTENTION_FUNCTIONS[engine.ATTENTION_NAME]
            out = attn(mod,q,key,value,scaling=128**-.5)[0]
            if oracle is not None:
                arm,kv = oracle
                k,v = key.clone(),value.clone()
                k[:,:,81:105],v[:,:,81:105] = kv[i]
                second = attn(mod,q,k,v,scaling=128**-.5)[0]
                for j in range(105,114):
                    if arm[(j-105)//3]=="0":
                        out[:,j] = second[:,j]
            x = x + out.transpose(1,2)[:,::7]*.03125
        return SimpleNamespace(past_key_values=DynamicCache.from_legacy_cache(cache),last_hidden_state=x)


class CacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        gen = torch.Generator().manual_seed(192)
        cls.original = torch.randn((1,4,114,128),generator=gen,dtype=torch.bfloat16)*.25
        cls.donor = cls.original.clone()
        cls.donor[:,:,81:105] = torch.randn((1,4,24,128),generator=gen,dtype=torch.bfloat16)*.25
        cls.lm = SimpleNamespace(text=CausalText(),n_layers=28)
        cls.p = pack()
        cls.b = ops.boundaries(cls.p)
        with ops.capture(cls.lm,cls.p) as ordinary:
            cls.target = cls.lm.text(cls.donor)
            cls.lm.text(past=cls.target.past_key_values)
        cls.kv = ordinary["kv"]
        cls.natural = cls.lm.text(cls.original)

    def test_full_endpoints_mixed_paths_and_decoder(self):
        for arm in ops.ARMS:
            with ops.mixed(self.lm,self.p,self.b,self.kv,arm) as t:
                out = self.lm.text(self.original)
                step = self.lm.text(past=out.past_key_values)
                self.lm.text(past=step.past_key_values)
            expected = (self.target if arm=="000" else self.natural if arm=="111"
                        else self.lm.text(self.original,oracle=(arm,self.kv)))
            self.assertTrue(torch.equal(out.last_hidden_state[:,:,105:],expected.last_hidden_state[:,:,105:]))
            self.assertTrue(torch.equal(out.last_hidden_state[:,:,:105],self.natural.last_hidden_state[:,:,:105]))
            for i,(actual,want) in enumerate(zip(step.past_key_values,expected.past_key_values)):
                for j,(a,b) in enumerate(zip(actual,want)):
                    self.assertTrue(torch.equal(a[:,:,105:-1],b[:,:,105:]))
                    kv = self.kv[i,j] if arm[2]=="0" else self.natural.past_key_values[i][j][:,:,81:105]
                    self.assertTrue(torch.equal(a[:,:,81:105],kv))
            self.assertEqual(t["steps"],3)
            self.assertTrue(t["cache_checked"])
            self.assertEqual(len(t["changed"]),28)

    def test_wrong_cache_and_hook_cleanup(self):
        with self.assertRaisesRegex(ValueError,"incorrect prefill or decoding cache"):
            with ops.mixed(self.lm,self.p,self.b,self.kv,"100"):
                out = self.lm.text(self.original)
                out.past_key_values[3][0][:,:,91].zero_()
                self.lm.text(past=out.past_key_values)
        with self.assertRaisesRegex(RuntimeError,"interrupted"):
            with ops.mixed(self.lm,self.p,self.b,self.kv,"000"):
                raise RuntimeError("interrupted")
        self.assertFalse(self.lm.text._forward_hooks)
        self.assertIs(engine.ALL_ATTENTION_FUNCTIONS[engine.ATTENTION_NAME],engine._attention)


if __name__=="__main__":
    unittest.main()
