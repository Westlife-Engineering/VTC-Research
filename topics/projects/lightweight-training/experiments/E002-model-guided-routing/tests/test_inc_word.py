"""CPU checks for H3. Uses the installed Qwen attention path with weightless projections."""
import copy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    Qwen2_5_VLAttention, Qwen2_5_VLTextConfig, Qwen2_5_VLRotaryEmbedding,
    apply_multimodal_rotary_pos_emb)

from e002 import inc_word_attention as op, inc_word_read as worker, inc_word_check as check
from e002 import lm as engine
from e002.questions import TYPE_OPTIONS, NONE


class Slice(nn.Module):
    def __init__(self, start):
        super().__init__()
        self.start = start

    def forward(self, x):
        return x[...,self.start:self.start+512]


def fixture():
    cfg = Qwen2_5_VLTextConfig(hidden_size=3584,num_attention_heads=28,num_key_value_heads=4,
        rope_scaling={"rope_type":"default","mrope_section":[16,24,24]},rope_theta=1e6)
    cfg._attn_implementation = engine.ATTENTION_NAME
    layers = [None]*14
    with torch.device("meta"):
        for layer in op.LAYERS:
            att = Qwen2_5_VLAttention(cfg,layer_idx=layer-1)
            att.q_proj,att.o_proj = nn.Identity(),nn.Identity()
            att.k_proj,att.v_proj = Slice(512),Slice(1536)
            layers.append(SimpleNamespace(self_attn=att.eval()))
    lm = SimpleNamespace(text=SimpleNamespace(layers=layers,rotary_emb=Qwen2_5_VLRotaryEmbedding(cfg)))
    x = torch.randn((1,193,3584),generator=torch.Generator().manual_seed(11)).bfloat16()
    pos = torch.arange(193).expand(3,1,193).clone()
    pos[1,0,81:105] += 3
    pos[2,0,81:105] += 5
    pack = SimpleNamespace(embeds=x,query_rows=torch.arange(81,105),ref_rows=torch.arange(15,79),
                           pred_row=192,pos=pos)
    plan = [dict(dot=i,end=i+1+(i%2)) for i in range(139,179,5)]
    return lm,pack,plan


def run(lm,p,plan,arm):
    with op.intervene(lm,p,plan,arm) as trace:
        phases = lm.text.rotary_emb(p.embeds,p.pos)
        for layer in op.LAYERS:
            module = lm.text.layers[layer-1].self_attn
            out = module(p.embeds,position_embeddings=phases)[0]
        # Generation restores SDPA. The temporary reader hooks must also ignore single-token calls.
        single = p.embeds[:,:1]
        trig = lm.text.rotary_emb(single,p.pos[:,:,:1])
        module.q_proj(single)
        assert len(trig)==2
    return out,trace


class Word(unittest.TestCase):
    def test_arm_formulas_and_zero_case(self):
        a,b,c = torch.randn((3,28,8,24),generator=torch.Generator().manual_seed(5)).unbind()
        aa,bb,cc = [x.log_softmax(-1) for x in (a,b,c)]
        for arm,rule in dict(SS=aa,contrast=2*aa-bb,remove=bb,sharp=2*aa,phase=2*aa-cc).items():
            stock,t,w,g = op.redistribute(a,b,c,arm)
            torch.testing.assert_close(t,rule.softmax(-1))
            torch.testing.assert_close(stock,a.softmax(-1))
            torch.testing.assert_close(w,op.tv(stock,t))
        for arm in ("contrast","remove","phase","shuffle"):
            stock,t,w,g = op.redistribute(a,a,a,arm)
            self.assertTrue(torch.equal(stock,t))
        with self.assertRaises(ValueError):
            op.redistribute(a,b,c,"other")

    def test_shuffle_and_saturated_shortfall(self):
        a = torch.zeros(1,24)
        b = torch.arange(24.).reshape(1,24)
        orig,t,goal,g = op.redistribute(a,b,b,"shuffle")
        shuffled = (-b).reshape(6,4).roll(1,-1).reshape(1,24).softmax(-1)
        torch.testing.assert_close(t,shuffled)
        torch.testing.assert_close(op.tv(orig,t),goal)
        # Swap a large positive contrast onto an already saturated maximum.
        a[0,-1] = 40
        b = a.clone()
        b[0,-2] -= 80
        orig,t,goal,g = op.redistribute(a,b,b,"shuffle")
        self.assertEqual(g.item(),max(op.GAINS))
        self.assertGreater((goal-op.tv(orig,t)).item(),.99)
        self.assertGreaterEqual(t.min().item(),0.)
        self.assertAlmostEqual(t.sum().item(),1.)

    def test_high_gain_probe_numerics(self):
        # Large gains expose FP32 rounding when combining the unnormalised log scores.
        rng = torch.Generator().manual_seed(991)
        for arm in ("contrast","remove","phase","sharp","shuffle"):
            for scale in (0.001,1.,5.,15.,30.,100.):
                a,b,c = torch.randn(3,512,24,generator=rng)*scale
                stock,target,goal,gain = op.redistribute(a,b,c,arm)
                probes = torch.stack((a,b,c,stock,target,stock*.33),1).tolist()
                for i,rows in enumerate(probes):
                    z = dict(layer=15,witness=[19,5],probe=rows,gain=int(gain[i]),
                             tv_max=1.,moved_max=1.,mass_max=1.)
                    check.probe(z,arm)

    def test_live_hooks_and_cpu_reconstruction(self):
        lm,p,plan = fixture()
        trig = lm.text.rotary_emb(p.embeds,p.pos)
        module = lm.text.layers[14].self_attn
        stock = module(p.embeds,position_embeddings=trig)[0]
        mask = torch.ones(193,dtype=torch.bool)
        mask[[z["end"] for z in plan]] = False
        starts = set()
        for arm in op.ARMS:
            out,trace = run(lm,p,plan,arm)
            check.verify_trace(trace,arm)
            self.assertTrue(torch.equal(out[:,mask],stock[:,mask]))
            self.assertEqual(torch.equal(out,stock),arm=="SS")
            self.assertIs(engine.ALL_ATTENTION_FUNCTIONS[engine.ATTENTION_NAME],engine._attention)
            self.assertFalse(module.q_proj._forward_hooks or lm.text.rotary_emb._forward_hooks)
            starts.add(trace[0]["initial"])
        self.assertEqual(len(starts),1)
        for name,bad in (("leak",1.),("mass_error",.1),("rope_error",.5),("changed_rows",9)):
            with self.assertRaises(ValueError):
                check.verify_trace([dict(trace[0],**{name:bad})]+trace[1:],"shuffle")
        damaged = copy.deepcopy(trace)
        damaged[2]["probe"][4].reverse()
        with self.assertRaises(ValueError):
            check.verify_trace(damaged,"shuffle")

    def test_rephasing_and_causality(self):
        lm,p,plan = fixture()
        out,trace = run(lm,p,plan,"contrast")
        layer = trace[0]
        h,t = layer["witness"]
        end,dot = plan[t]["end"],plan[t]["dot"]
        q = p.embeds.reshape(1,193,28,128).transpose(1,2)
        k = lm.text.layers[14].self_attn.k_proj(p.embeds).reshape(1,193,4,128).transpose(1,2)
        trig = lm.text.rotary_emb(p.embeds,p.pos)
        args = (*trig,[16,24,24])
        for i,(what,where) in enumerate(((end,end),(dot,end),(end,dot))):
            raw = q.clone()
            raw[:,:,where] = q[:,:,what]
            rotated,keys = apply_multimodal_rotary_pos_emb(raw,k,*args)
            expected = keys[0,h//7,81:105].float() @ rotated[0,h,where].float() * 128**-.5
            torch.testing.assert_close(torch.tensor(layer["probe"][i]),expected,atol=2e-6,rtol=1e-5)
        p.embeds[:,end+1:] *= -4
        changed,_ = run(lm,p,plan,"contrast")
        self.assertTrue(torch.equal(out[:,:end+1],changed[:,:end+1]))
        with self.assertRaises(ValueError):
            with op.intervene(lm,p,plan,"phase"):
                pass
        self.assertFalse(lm.text.rotary_emb._forward_hooks)
        self.assertIs(engine.ALL_ATTENTION_FUNCTIONS[engine.ATTENTION_NAME],engine._attention)

    def test_tokens_without_truth(self):
        class Char:
            @staticmethod
            def encode(line,add_special_tokens=False):
                return list(map(ord,line))

            @staticmethod
            def decode(ids):
                return "".join(map(chr,ids))
        menu = dict(zip("ABCDEFGHI",TYPE_OPTIONS))
        options = {k:TYPE_OPTIONS[v] for k,v in menu.items()}
        text = "".join(f"{k}. {v}\n" for k,v in options.items())
        ids = torch.tensor([[0]*(138+op.REMOVED)+Char.encode(text)])
        rows = torch.arange(138,138+len(text)-1)
        plan = op.readers(Char,ids,rows,menu,options)
        self.assertEqual(len(plan),8)
        self.assertNotIn(NONE,[z["code"] for z in plan])
        ids[0,plan[0]["dot"]+op.REMOVED] = ord("?")
        with self.assertRaises(ValueError):
            op.readers(Char,ids,rows,menu,options)

    def test_strict_reuse_and_replay(self):
        ledger = SimpleNamespace(add=lambda **kw:None)
        q = dict(question_id="q")
        key = ("SS","shift","q")
        old = dict(key=list(key),reused_from=["old"],input={},margin=1.,
                   answer=dict(decode_ok=True,steps=1,text="A"),scores={},seconds=.1)
        r = worker.record(None,None,[],q,key,{},old,{},False,ledger)
        self.assertEqual(r["reused_from"],list(key))
        self.assertEqual(r["trace"],[])
        lm = SimpleNamespace(text=SimpleNamespace(config=SimpleNamespace(_attn_implementation="sdpa")))
        changed = dict(old,answer=dict(old["answer"],text="B"))
        with patch.object(worker,"same",return_value=True), patch.object(worker,"intervene"), \
             patch.object(worker,"answer_record",return_value=changed):
            with self.assertRaises(ValueError):
                worker.record(lm,None,[],q,key,{},old,{},True,ledger)


if __name__=="__main__":
    unittest.main()
