"""O4 CPU tests. Weightless stand-ins for projections, SDPA and a growing cache."""
import hashlib
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn
from transformers.cache_utils import DynamicCache
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_multimodal_rotary_pos_emb

from e002 import inc_cycle as worker
from e002 import inc_cycle_hook as hook
from e002.lm import Packed


def sample():
    n = 37
    pos = torch.arange(n).repeat(3,1,1)
    pos[0,0,21:33] = 21
    pos[1,0,21:33] //= 4
    pos[2,0,21:33] %= 4
    h = torch.randn((1,n,6),generator=torch.Generator().manual_seed(123)).bfloat16()
    return Packed(h,pos,torch.arange(2,18),torch.arange(21,33),torch.tensor([34]),torch.tensor([]),
                  n-1,[torch.arange(2,18),torch.arange(602,614)],None,None)


class Rotary(nn.Module):
    def forward(self, hidden, pos):
        angle = pos.unsqueeze(-1)*torch.tensor([.1,.2,.3]*2)
        return angle.cos().bfloat16(),angle.sin().bfloat16()


class Attention(nn.Module):
    def __init__(self,i):
        super().__init__()
        self.layer_idx = i
        self.config = SimpleNamespace(_attn_implementation="sdpa")
        self.is_causal,self.sliding_window = True,None
        self.head_dim,self.num_key_value_heads = 6,1
        self.rope_scaling = {"mrope_section":[1,1,1]}
        self.q_proj,self.k_proj,self.v_proj = nn.Identity(),nn.Identity(),nn.Identity()
        self.fault = None

    def forward(self,hidden_states,attention_mask,past_key_value,position_embeddings,**kw):
        self.read = hidden_states,position_embeddings,attention_mask
        q,k,v = [proj(hidden_states).unsqueeze(1) for proj in (self.q_proj,self.k_proj,self.v_proj)]
        q,k = apply_multimodal_rotary_pos_emb(q,k,*position_embeddings,[1,1,1])
        if self.fault=="key":
            k = k.flip(2)
        i = self.layer_idx
        k,v = past_key_value.update(k,v,i,dict(cache_position=kw["cache_position"]))
        if self.fault=="prefix" and k.shape[2]>q.shape[2]:
            v[:,:,0] = 0
        out = nn.functional.scaled_dot_product_attention(q.float(),k.float(),v.float(),
                  attn_mask=None if attention_mask is None else attention_mask.float(),
                  is_causal=attention_mask is None and q.shape[2]>1)
        self.raw = out[:,0].bfloat16()
        return self.raw,None


class Text(nn.Module):
    def __init__(self):
        super().__init__()
        self.rotary_emb = Rotary()
        self.layers = nn.ModuleList([nn.ModuleDict({"self_attn":Attention(i)}) for i in range(28)])

    def forward(self,h,pos,cache=None):
        rope = self.rotary_emb(h,pos)
        start = cache[0][0].shape[-2] if cache else 0
        cache = DynamicCache() if cache is None else cache
        cp = torch.arange(start,start+h.shape[1])
        self.states = []
        for layer in self.layers:
            self.states.append(h)
            out,_ = layer.self_attn(hidden_states=h,position_embeddings=rope,cache_position=cp,
                         attention_mask=None,position_ids=pos[0],past_key_value=cache,use_cache=True)
            h = h+out*.125
        self.states.append(h)
        return SimpleNamespace(last_hidden_state=h,past_key_values=cache)


class TestCycle(unittest.TestCase):
    def setUp(self):
        self.pack = sample()
        self.lm = SimpleNamespace(n_layers=28,text=Text().eval())

    def assert_clean(self):
        for module in self.lm.text.modules():
            self.assertFalse(module._forward_pre_hooks or module._forward_hooks)

    def drive(self,arm,physical=False):
        p = hook.physical_reverse(self.pack) if physical else self.pack
        text = self.lm.text
        with hook.read_order(self.lm,p,arm,physical) as trace:
            out = text(p.embeds,p.pos)
            states = list(text.states)
            prefill = [(layer.self_attn.read,layer.self_attn.raw) for layer in text.layers]
            output = [out.last_hidden_state[:,-1:]]
            for i in (1,2):
                pos = torch.full((3,1,1),36+i)
                out = text(output[-1],pos,out.past_key_values)
                output.append(out.last_hidden_state)
                self.assertTrue(all(layer.self_attn.read[2] is None for layer in text.layers))
        self.assert_clean()
        self.assertEqual([x["cache_position"] for x in trace["steps"]],[list(range(37)),[37],[38]])
        self.assertEqual([x["cache_lengths"] for x in trace["steps"]],[[n]*28 for n in (37,38,39)])
        return trace,states,prefill,torch.cat(output,1)

    def test_read_order_and_inverse(self):
        orders = {"F":"F"*28,"R":"R"*28,"FR":"FR"*14,"RF":"RF"*14,
                  "F14R14":"F"*14+"R"*14,"R14F14":"R"*14+"F"*14}
        pos = self.pack.pos.clone()
        pos[:,:,21:33] = pos[:,:,21:33].flip(2)
        normal = self.lm.text.rotary_emb(None,self.pack.pos)
        reverse = self.lm.text.rotary_emb(None,pos)
        digests = set()
        for arm,order in orders.items():
            trace,states,reads,_ = self.drive(arm)
            digests.add(trace["steps"][0]["kv_sha256"])
            self.assertEqual(trace["order"],order)
            self.assertEqual(trace["changed"],[12 if x=="R" else 0 for x in order])
            for i,((h,rope,mask),out) in enumerate(reads):
                self.assertIsNone(mask)
                actual = states[i].clone()
                expected = out.clone()
                if order[i]=="R":
                    actual[:,21:33] = actual[:,21:33].flip(1)
                    expected[:,21:33] = expected[:,21:33].flip(1)
                self.assertTrue(torch.equal(actual,h))
                self.assertTrue(torch.equal(states[i]+expected*.125,states[i+1]))
                for a,b in zip(rope,reverse if order[i]=="R" else normal):
                    self.assertTrue(torch.equal(a,b))
        self.assertEqual(len(digests),6)

    def test_physical_prefill_and_decode(self):
        trace,_,_,result = self.drive("R")
        other,_,_,physical = self.drive("R",True)
        self.assertTrue(torch.equal(result,physical))
        self.assertEqual(other["changed"],[0]*28)
        for x,y in zip(trace["steps"],other["steps"]):
            self.assertEqual(x["kv_sha256"],y["kv_sha256"])
        self.assertNotEqual(trace["steps"][0]["position_sha256"],other["steps"][0]["position_sha256"])
        self.assertEqual(trace["steps"][1:],other["steps"][1:])

    def test_worker_physical_evidence(self):
        def forward(lm,p,q,sel,variant,support):
            result = lm.text(p.embeds,p.pos)
            hidden = result.last_hidden_state[:,-1:]
            result = lm.text(hidden,torch.full((3,1,1),37),result.past_key_values)
            score = float(result.last_hidden_state[0,0,0])
            return dict(input=dict(query_index=p.index[1].tolist()),answer=dict(steps=2,decode_ok=True),
                        margin=score,scores={"Yes":score,"No":0.},seconds=0.)
        ledger = Mock()
        with patch.object(worker,"answer_record",side_effect=forward):
            row = worker.answer(self.lm,self.pack,{},dict(support="R1"),"R","base",({},{}),True,ledger)
        self.assert_clean()
        self.assertEqual(ledger.add.call_count,2)
        self.assertEqual(row["physical"]["trace"]["changed"],[0]*28)
        self.assertEqual(row["trace"]["changed"],[12]*28)
        row["physical"]["trace"]["steps"][-1]["kv_sha256"] = "f"*64
        with self.assertRaisesRegex(ValueError,"cache mismatch"):
            worker.compare_reverse(row,row["physical"])

    def test_exact_mask_without_decode_effect(self):
        _,_,original,a = self.drive("mask")
        _,_,cut,b = self.drive("cut")
        self.assertFalse(torch.equal(a,b))
        for ((_,_,m),_),((_,_,c),_) in zip(original,cut):
            self.assertEqual(m.shape,c.shape)
            self.assertEqual(m.dtype,c.dtype)
            self.assertEqual(c.dtype,torch.bfloat16)
            self.assertTrue(torch.equal(m[0,0]==0,torch.ones((37,37),dtype=torch.bool).tril()))
            self.assertEqual((m!=c).sum(),66)
            self.assertEqual(set(map(tuple,(m[0,0]!=c[0,0]).nonzero().tolist())),
                             {(i,j) for i in range(21,33) for j in range(21,i)})
            self.assertTrue(torch.isneginf(c[c!=0]).all())

    def test_tampered_cache_and_cleanup(self):
        layer = self.lm.text.layers[4].self_attn
        for fault,reason in (("key","observed projections"),("prefix","cache prefix")):
            layer.fault = fault
            with self.assertRaisesRegex(ValueError,reason):
                self.drive("RF")
            self.assert_clean()
        layer.fault = None
        self.drive("F")

    def test_endpoint_and_reuse(self):
        p = self.pack
        sel = dict(support="R2",support_view_id="reference",ref_anchors=list(range(16)),
                   query_cells=list(range(12)),template_sha256="template",pos_sha256="pos",
                   row_hashes=["r","ri","v","vi"])
        a = dict(decode_ok=True,ids=[1],text="Yes",first_token=1,library_token=1,bf16_tie=False)
        q = dict(question_id="q",pair_id="p",body="Test")
        inp = dict(rows_ref=16,rows_query=12,length=37,text_tokens=9,stem_tokens=1,option_tokens=0,
                   query_index=p.index[1].tolist())
        row = dict(key=["core12.pool","r2","q"],selection=sel,answer=a,input=inp,truth_letter="Yes",
                   pair_id="p",question_id="q",body_sha256=hashlib.sha256(b"Test").hexdigest(),
                   scores={"Yes":0.,"No":-1.},support="R2",margin=1.)
        worker.endpoint(row,q,p,sel)
        for field in ("row_hashes","ref_anchors","query_cells","pos_sha256","template_sha256","support_view_id"):
            with self.assertRaisesRegex(ValueError,"endpoint"):
                worker.endpoint(row,q,p,dict(sel,**{field:"changed"}))
        args = self.lm,p,q,sel,"F","r2",(row,{"line":2})
        with patch.object(worker,"generate",return_value=dict(row)) as ask:
            rec = worker.answer(*args,False,Mock())
            self.assertEqual(rec["reused_from"],row["key"])
            self.assertIsNone(rec["trace"])
            ask.assert_not_called()
            self.assertTrue(worker.answer(*args,True,Mock())["replay"])
            ask.return_value = dict(row,margin=0.)
            with self.assertRaisesRegex(ValueError,"F replay"):
                worker.answer(*args,True,Mock())


if __name__=="__main__":
    unittest.main()
