"""CPU-only depth protocol tests with synthetic causal states and a tiny vocabulary."""
from copy import deepcopy
import json
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

import depth_model as model
import depth_plan as plan
import directed_model as dm
from runio import sha_tensor


def prompt(start):
    qpos = torch.arange(576)+start
    ids = torch.arange(613).view(1,-1).clone()
    ids[0,qpos] = 151655
    hidden = ((torch.arange(613*8).view(1,613,8)%89-44)/64).bfloat16()
    pos = torch.arange(613).expand(3,1,-1).clone()
    pos[0,0,qpos] = start
    pos[1,0,qpos] = start+torch.arange(576)//24
    pos[2,0,qpos] = start+torch.arange(576)%24
    pos[:,:,start+576:] -= 576-24
    return NS(hidden=hidden, query=hidden[0,qpos].clone(), pos=pos, qpos=qpos, ref_n=0,
              mask=torch.ones_like(ids), inputs=ids, shape=(24,24))


class Projection(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.rows = []
        self.break_second = False

    def forward(self, x):
        self.rows.append(x.size(1))
        logits = x.clone()
        if self.break_second and len(self.rows) == 2:
            # A corruption invisible to a check of final-token yes/no alone.
            logits[0,0,0] = 32.
        return logits


class Host:
    def __init__(self):
        self.model = NS(lm_head=Projection())
        self.q = NS(_new_dynamic_cache=self.new_cache)
        self.lm = NS(config=None)
        self.caches = []
        self.trace = []
        self.leak = False

    def new_cache(self, config):
        cache = NS(key_cache=[], value_cache=[])
        self.caches.append(cache)
        return cache

    def compact(self, p, ids, check=False):
        text = (p.inputs[0] != 151655).nonzero().flatten()
        vision = p.qpos if ids is None else p.qpos[ids]
        ix = torch.cat((text,vision)).sort().values
        return p.hidden[:,ix], p.mask[:,ix], p.pos[:,:,ix]

    def masked(self, q, lm, x, pos, mask, cache, begin, end):
        assert cache is self.caches[-1] and not cache.key_cache and not cache.value_cache
        self.trace.append((begin,end,x.clone(),pos.clone()))
        entry = x.new_zeros(1).expand(1,4,x.size(1),128)
        for slots in (cache.key_cache,cache.value_cache):
            slots.extend([[] for _ in range(begin)] + [entry]*(end-begin))
            if self.leak and begin:
                slots[0] = entry
        # Each output depends on all preceding rows, its original three coordinates,
        # and absolute layer number. Caching a former prefix would change this path.
        scale = torch.arange(1, x.size(1)+1).view(1,-1,1)
        coords = pos.float().sum(0).unsqueeze(-1)*.0002
        for layer in range(begin,end):
            z = x.float()
            x = (.875*z+.125*z.cumsum(1)/scale+coords+.0001*layer).bfloat16()
        return x


def read(host, x, audit=False):
    logits = host.model.lm_head(x)[0,-1]
    values = torch.log_softmax(logits.float(),dim=-1)
    y, n = float(values[2]), float(values[4])
    return y-n, y, n, logits.clone() if audit else None


def score(host, p, ids):
    x, mask, pos = host.compact(p,ids)
    out = dm.segment(host,x,pos,mask,0,28)
    return (*read(host,out)[:3],pos)


class Depth(unittest.TestCase):
    def setUp(self):
        self.host = Host()
        self.order = list(range(575,0,-3))
        # Keep dm.inputs and dm.segment including their cache checks.
        for stub in (patch.multiple(model, WIDTH=8, VOCAB=8, score=score),
                     patch.multiple(dm, masked_forward=self.host.masked, read=read)):
            stub.start()
            self.addCleanup(stub.stop)

    def test_shared_depth_and_unshared_paths(self):
        for layout,a in (("R",1),("A",18),("F",36)):
            p = prompt(a)
            order = [] if layout == "F" else self.order
            old = deepcopy(p)
            h = self.host
            h.trace.clear()
            h.model.lm_head.rows.clear()
            out = model.run(h,p,layout,order)
            self.assertEqual(list(out), ["parent", *plan.modes(layout)])
            self.assertEqual(json.loads(json.dumps(out,allow_nan=False)),out)
            n = 613 if layout == "F" else 229
            expected = [(0,7,n),(7,28,37),(7,14,n),(14,28,37),(14,21,n),(21,28,37),(21,28,n)]
            if layout != "F":
                expected += [(0,28,85),(0,28,133),(0,28,181)]
            self.assertEqual([(lo,hi,x.size(1)) for lo,hi,x,_ in h.trace],expected)
            self.assertEqual(h.model.lm_head.rows, [37,37,37,n]+([] if n==613 else [85,133,181]))
            for j,cut in enumerate((7,14,21)):
                info = out[f"stop{cut}"]
                _,_,x,pos = h.trace[2*j+1]
                self.assertEqual(sha_tensor(x),info["exit_text_sha"])
                self.assertTrue(torch.equal(pos,p.pos[:,:,p.inputs[0]!=151655]))
                self.assertEqual(pos[0,0,-1].item(),60)
                self.assertEqual(info["initial_hash"],out["parent"]["initial_hash"])
                self.assertEqual(info["input_sha"],out["parent"]["input_sha"])
            for mode,r in out.items():
                if not mode.startswith("stop"):
                    self.assertIsNone(r["exit_text_sha"])
                    self.assertEqual(r["position_hash"],r["initial_hash"])
                count = 192 if mode == "parent" else plan.schedule(layout,mode)["visual"]
                selected = list(range(576)) if layout == "F" else sorted(order[:count])
                ix = list(range(a))+[a+i for i in selected]+list(range(a+576,613))
                self.assertEqual(r["input_sha"],sha_tensor(p.hidden[:,ix]))
                self.assertEqual(r["initial_hash"],sha_tensor(p.pos[:,:,ix]))
                h.trace.clear()
                with patch.object(model,"sha_tensor",side_effect=AssertionError):
                    s,y,no,pos = model.single(h,p,layout,order,mode)
                self.assertEqual((s,y,no,sha_tensor(pos)), tuple(r[k] for k in ("score","yes","no","position_hash")))
                self.assertEqual(len(h.trace),2 if mode.startswith("stop") else 1)
                self.assertEqual(sum(end-begin for begin,end,_,_ in h.trace),28)
            self.assertEqual(model.run(h,p,layout,order,audit=True),out)
            self.assertFalse(h.model.lm_head._forward_hooks)
            self.assertEqual(len({id(c) for c in h.caches}),len(h.caches))
            for field in ("inputs","mask","pos","qpos","query","hidden"):
                self.assertTrue(torch.equal(getattr(p,field),getattr(old,field)))

    def test_invalid_identity_or_order(self):
        p = prompt(11)
        with self.assertRaises(AssertionError):
            model.single(self.host,p,"F",[],"thin7")
        for layout,order in (("F",self.order),("A",[]),("X",self.order),("R",tuple(self.order)),
                             ("R",self.order[:-1]),("R",[True]+self.order[1:]),
                             ("A",[576]+self.order[1:]),("A",[self.order[-1]]+self.order[1:])):
            with self.assertRaises(AssertionError):
                model.run(self.host,p,layout,order)
        for field,i in (("inputs",(0,0)),("qpos",1),("pos",(0,0,-1)),("mask",(0,0)),
                        ("query",(1,0))):
            bad = deepcopy(p)
            if field=="inputs":
                bad.inputs[i] = 151655
            else:
                getattr(bad,field)[i] += 1
            with self.assertRaises(AssertionError):
                model.run(self.host,bad,"R",self.order)
        self.assertFalse(self.host.trace)

    def test_non_final_projection_or_cache_damage(self):
        for kind in ("projection","cache","cut"):
            head = self.host.model.lm_head
            head.rows.clear()
            head.break_second = kind == "projection"
            self.host.leak = kind == "cache"
            real = model._text
            def broken(*args):
                x,pos,mask = real(*args)
                return (x.flip(1),pos,mask) if kind=="cut" else (x,pos,mask)
            with patch.object(model,"_text",broken), self.assertRaises(AssertionError):
                model.run(self.host,prompt(13),"F",[],audit=True)
            self.assertFalse(head._forward_hooks)


if __name__ == "__main__":
    unittest.main()
