"""K9 offline unit tests with a small causal BF16 recurrence and literal menu."""
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from transformers import DynamicCache

from e002 import inc_wordswap as w, inc_wordswap_check as c, inc_wordswap_stats as stats
from e002.questions import TYPE_OPTIONS, NONE
from e002.config import VISION_END


class Tokenizer:
    """Space-prefixed names are one or two tokens. Menu letters are singletons."""
    def __init__(self):
        self.strings = list("ABCDEFGHI.\n")
        self.ids = {}
        for i,phrase in enumerate(TYPE_OPTIONS.values()):
            text = " "+phrase
            start = len(self.strings)
            self.strings.extend([text] if i in (0,2,4) else [text[:2],text[2:]])
            self.ids[text] = list(range(start,len(self.strings)))

    def encode(self,text,add_special_tokens=False):
        if text.startswith(" "):
            return self.ids[text]
        return [self.strings.index(text[0]),9,*self.ids[text[2:-1]],10]

    def decode(self,ids):
        return "".join(self.strings[i] for i in ids)


def fixture(extra=0):
    tok = Tokenizer()
    codes = sorted(k for k in TYPE_OPTIONS if k!=NONE)
    codes.insert(4,NONE)
    menu = dict(zip("ABCDEFGHI",codes,strict=True))
    options = {k:TYPE_OPTIONS[v] for k,v in menu.items()}
    # Assign five two-token names, three singletons, and an unselected two-token none.
    for i,code in enumerate(codes):
        text = " "+TYPE_OPTIONS[code]
        start = len(tok.strings)
        tok.strings.extend([text] if i<3 else [text[:2],text[2:]])
        tok.ids[text] = list(range(start,len(tok.strings)))
    lines = [k+". "+v+"\n" for k,v in options.items()]
    q = dict(menu=menu,options=options,body="Question\n"+"".join(lines)+"Answer")
    raw = [i for line in lines for i in tok.encode(line)]
    full = [0]*(105+w.REMOVED+extra)+[VISION_END,0,0]+raw+[0]*4
    n = len(full)-w.REMOVED-extra
    pack = SimpleNamespace(embeds=torch.empty(1,n,1),ref_rows=torch.arange(15,79),
        query_rows=torch.arange(81,105),input_ids=torch.tensor([full]),pred_row=n-1,
        stem_rows=torch.arange(106,108),option_rows=torch.arange(108,108+len(raw)-1))
    return tok,q,pack


class Causal(torch.nn.Module):
    """Reference prefill computes both sources explicitly at every layer."""
    def forward(self,x=None,past=None,manual=None):
        if past is not None:
            cache = [tuple(torch.cat((z,z[:,:,-1:]),2) for z in pair) for pair in past]
            return SimpleNamespace(past_key_values=DynamicCache.from_legacy_cache(cache))
        cache = []
        for i in range(28):
            mod = SimpleNamespace(layer_idx=i,is_causal=True,num_key_value_groups=7)
            q,k,v = x.repeat_interleave(7,1),x.clone(),x.roll(1,-1)
            cache.append((k,v))
            attn = w.engine.ALL_ATTENTION_FUNCTIONS[w.engine.ATTENTION_NAME]
            out = attn(mod,q,k,v,scaling=128**-.5)[0]
            if manual is not None:
                source,replace = manual
                dk,dv = k.clone(),v.clone()
                dk[:,:,81:105],dv[:,:,81:105] = source[i]
                other = attn(mod,q,dk,dv,scaling=128**-.5)[0]
                out[:,replace] = other[:,replace]
            x = x+out.transpose(1,2)[:,::7]*.03125
        return SimpleNamespace(past_key_values=DynamicCache.from_legacy_cache(cache),x=x)


class TestK9(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tok,q,p = fixture()
        cls.pack,cls.rows = p,w.reader_rows(tok,p,q)
        cls.lm = SimpleNamespace(text=Causal(),n_layers=28)
        gen = torch.Generator().manual_seed(123)
        cls.x = torch.randn((1,4,p.pred_row+1,128),generator=gen,dtype=torch.bfloat16)*.25
        cls.y = cls.x.clone()
        cls.y[:,:,81:105] *= -1
        with w.ops.capture(cls.lm,p) as state:
            cls.alt = cls.lm.text(cls.y)
        cls.kv = state["kv"]
        cls.base = cls.lm.text(cls.x)

    def test_literal_rows_and_none_exclusion(self):
        for extra in (0,200):
            tok,q,p = fixture(extra)
            actual = w.reader_rows(tok,p,q)
            self.assertEqual(actual,c.reader_rows(SimpleNamespace(tok=tok),q,w.ops.boundaries(p)))
            self.assertEqual(actual,self.rows)
            self.assertEqual(actual[0][:5],[110,114,118,122,123])
            self.assertEqual(actual[1][:5],[109,113,117,120,121])
            self.assertTrue(set(range(125,130)).isdisjoint(actual[0]+actual[1]))
            p.input_ids[0,109+w.REMOVED+extra] = 0
            with self.assertRaises(ValueError):
                w.reader_rows(tok,p,q)

    def test_causal_oracle_and_decode(self):
        post = set(range(105,self.pack.pred_row+1))
        words,prefix = map(set,self.rows)
        for name,replaced in (("000",post),("111",set()),("W_only",post-words),
                              ("P_only",post-prefix),("W_drop",words),("P_drop",prefix)):
            with w.mixed(self.lm,self.pack,self.rows,self.kv,name) as trace:
                result = self.lm.text(self.x)
                step = self.lm.text(past=result.past_key_values)
                self.lm.text(past=step.past_key_values)
            want = self.alt if name=="000" else self.base if name=="111" else (
                self.lm.text(self.x,manual=(self.kv,sorted(replaced))))
            self.assertTrue(torch.equal(result.x[:,:,105:],want.x[:,:,105:]))
            self.assertTrue(torch.equal(result.x[:,:,:105],self.base.x[:,:,:105]))
            for i,(a,b) in enumerate(zip(step.past_key_values,want.past_key_values)):
                for j,(actual,expected) in enumerate(zip(a,b)):
                    self.assertTrue(torch.equal(actual[:,:,105:-1],expected[:,:,105:]))
                    cache = self.kv[i,j] if max(post) in replaced else self.base.past_key_values[i][j][:,:,81:105]
                    self.assertTrue(torch.equal(actual[:,:,81:105],cache))
            self.assertEqual(trace["steps"],3)
            self.assertTrue(trace["cache_checked"])
            w.ops.verify_counts(trace["changed"],c.MASK[name],[105,118,131,self.pack.pred_row+1])

    def test_cache_corruption_and_cleanup(self):
        with self.assertRaisesRegex(ValueError,"incorrect prefill"):
            with w.mixed(self.lm,self.pack,self.rows,self.kv,"W_only"):
                out = self.lm.text(self.x)
                out.past_key_values[5][1][:,:,91].zero_()
                self.lm.text(past=out.past_key_values)
        self.assertIs(w.engine.ALL_ATTENTION_FUNCTIONS[w.engine.ATTENTION_NAME],w.engine._attention)
        self.assertFalse(self.lm.text._forward_hooks)
        with self.assertRaises(ValueError):
            w.groups([self.rows[0]]*2,150,"cpu")

    def test_necessity_sign(self):
        vals = {"000":0.,"W_only":5.,"P_only":2.,"W_drop":1.,"P_drop":8.,"111":9.}
        effects = stats.effects(vals)
        self.assertEqual(effects["only_W_minus_P"],3.)
        self.assertEqual(effects["drop_W_minus_P"],7.)
        self.assertEqual(effects["W_drop"],8.)
        self.assertEqual(effects["P_drop"],1.)
        self.assertEqual(w.BITS,c.MASK)

    def test_matched_bootstrap_and_weighting(self):
        values = {k:np.array([[v],[v],[0.]]) for k,v in zip(
            w.ARMS,(0.,1.,1.,0.,0.,1.),strict=True)}
        vec = {(m,k):{"joint":v if m=="ad" else 0*v} for m in stats.j8.MODELS for k,v in values.items()}
        out = {n:[] for n in ("main","effects","products","transitions")}
        stats.compare(vec,np.ones(3,bool),dict(role="V",subset="all",menu="joint"),("correct",),
                      ["a","b"],np.array([0,0,1]),np.array([.5,.5,1.]),out)
        self.assertEqual([r["value"] for r in out["effects"] if r["contrast"]=="drop_W_minus_P"],[.5,0.,.5])
        r, = [r for r in out["transitions"] if r["contrast"]=="drop_W_minus_P" and r["model"]=="ad"]
        self.assertEqual((r["gained"],r["lost"]),(2,0))


if __name__=="__main__":
    unittest.main()
