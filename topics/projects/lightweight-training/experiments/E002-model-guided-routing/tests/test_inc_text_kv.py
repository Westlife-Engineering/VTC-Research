"""Synthetic CPU checks for D6.9. No model weights, images, or run directories."""
import unittest
from types import SimpleNamespace

import torch

from e002 import inc_text_kv as worker, inc_text_kv_check as check
from e002.inc_text_kv import ARMS, Q, kv, rx


def tensors(n):
    g = torch.Generator().manual_seed(348)
    return tuple(torch.randn((1,h,w,8),generator=g) for h,w in ((4,n-591),(2,n),(2,n)))


class Text(torch.nn.Module):
    """Small causal recurrence exercising the real suffix hooks and cache."""
    def __init__(self,n):
        super().__init__()
        self.q,self.k,self.v = tensors(n)
        self.final = []

    def forward(self,inputs_embeds,past_key_values,**kwargs):
        cache = past_key_values
        q,k,v = self.q,self.k[:,:,591:],self.v[:,:,591:]
        decode = inputs_embeds.size(1)==1
        for i in range(28):
            key,val = cache.update(k[:,:,:1] if decode else k,v[:,:,:1] if decode else v,i)
            if decode:
                self.final.append((key[:,:,Q].clone(),val[:,:,Q].clone()))
                continue
            module = SimpleNamespace(layer_idx=i,num_key_value_groups=2)
            out,_ = kv.engine.ALL_ATTENTION_FUNCTIONS[kv.engine.ATTENTION_NAME](module,q,key,val,scaling=.25)
            z = out.transpose(1,2)
            q = self.q+.2*z
            k = self.k[:,:,591:]+.1*z[:,:2]
            v = self.v[:,:,591:]+.2*z[:,2:]
        return SimpleNamespace(past_key_values=cache)


class CrossTests(unittest.TestCase):
    def test_explicit_mask_order_and_live_rows(self):
        for length in (656,685,704):
            q,k,v = tensors(length)
            keep = rx.columns(length,"cpu")
            thin = k.index_select(2,keep),v.index_select(2,keep)
            clean = kv.suffix_sdpa(q,*thin,2,.25)
            for arm in ARMS:
                pair = tuple(x[:,:,Q]*(1 if s=="S" or arm=="FF" else -1) for x,s in zip((k,v),arm))
                out,edited,_ = worker.route(kv.suffix_sdpa,arm,keep,pair,q,k,v,2,.25)
                self.assertLess(worker.witness(q,k,v,pair,2,.25,out)[1].item(),1e-5)
                if arm in worker.ENDS:
                    ref,_ = rx.mix(kv.suffix_sdpa,worker.ENDS[arm],keep,q,k,v,2,.25)
                    self.assertTrue(torch.equal(out,ref))
                else:
                    self.assertTrue(torch.equal(out[:,:26],clean[:,:26]))
                    self.assertFalse(torch.equal(out[:,26:],clean[:,26:]))
                    for j,x in enumerate(edited):
                        self.assertTrue(torch.equal(x[:,:,81:105],pair[j]))
                        self.assertTrue(torch.equal(x[:,:,:81],thin[j][:,:,:81]))
                        self.assertTrue(torch.equal(x[:,:,105:],thin[j][:,:,105:]))
                    bad = v.clone()
                    bad[:,:,-1] += 32
                    after = worker.route(kv.suffix_sdpa,arm,keep,pair,q,k,bad,2,.25)[0]
                    self.assertTrue(torch.equal(after[:,:-1],out[:,:-1]))

    def test_recurrence_isolation_cache_and_trace(self):
        n = 656
        lm = SimpleNamespace(text=Text(n))
        pack = SimpleNamespace(embeds=torch.zeros(1,n,8),pos=torch.zeros(3,1,n,dtype=torch.long))
        bank = dict(data=[(lm.text.k[:,:,:591],lm.text.v[:,:,:591])]*28,
                    full_hash="prefix",prefix=["a","b"])
        donors,traces = {},{}
        for arm in ARMS:
            lm.text.final.clear()
            with worker.crossed(lm,pack,bank,arm,donors,True) as trace:
                track = lm.text(inputs_embeds=pack.embeds,position_ids=pack.pos,use_cache=True).past_key_values
                for _ in range(2):
                    lm.text(inputs_embeds=pack.embeds[:,:1],past_key_values=track,use_cache=True)
            traces[arm] = trace
            self.assertEqual(len(lm.text.final),56)
            for i,layer in enumerate(lm.text.final):
                for j,x in enumerate(layer):
                    self.assertTrue(torch.equal(x,donors[arm[j]][i%28][j]))
        diag = {"S":traces["SS"],"F":traces["FF"]}
        ff = dict(input=dict(length=n),selection={},readers=diag["F"])
        for a,h in traces.items():
            row = dict(ff,arm=a,text_kv=h,answer=dict(steps=3))
            self.assertEqual(check.trace_check(row,ff,diag,True)["cache_checks"],3)
            with self.assertRaises(AssertionError):
                check.trace_check(dict(row,text_kv=dict(h,cache_checks=1)),ff,diag,True)
            with self.assertRaises(AssertionError):
                check.trace_check(dict(row,text_kv=dict(h,exposed=h["exposed"][::-1])),ff,diag,True)
        original = kv.suffix_sdpa
        with self.assertRaises(RuntimeError):
            with worker.crossed(lm,pack,bank,"SS",{}):
                raise RuntimeError()
        self.assertIs(kv.suffix_sdpa,original)
        self.assertFalse(lm.text._forward_hooks or lm.text._forward_pre_hooks)

    def test_complete_and_missing_questions(self):
        questions = {i:[dict(question_id=f"{i}/{j}") for j in range(6-i)] for i in (0,1)}
        for sup,variant in rx.VARIANT.items():
            keys = worker.expected([1,0],questions,sup)
            self.assertEqual(len(keys),44)
            self.assertEqual(keys[:4],[(a,variant,"1/0") for a in ARMS])
        with self.assertRaises(AssertionError):
            worker.expected([0,0],questions,"R1")


if __name__=="__main__":
    unittest.main()
