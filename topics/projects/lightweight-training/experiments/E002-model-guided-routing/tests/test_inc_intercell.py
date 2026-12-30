"""Synthetic CPU checks for O3. No checkpoint or discovery images are read."""
import base64
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from e002 import inc_intercell as worker, inc_intercell_attention as op
from e002.config import VISION_END


def pack(x):
    return SimpleNamespace(embeds=x.transpose(1,2),ref_rows=torch.arange(15,79),
        query_rows=torch.arange(81,105),input_ids=torch.tensor([[0]*105+[VISION_END]+[0]*14]),
        pred_row=119,stem_rows=torch.arange(106,108),option_rows=torch.arange(108,116))


class Causal(torch.nn.Module):
    def forward(self,x=None,past=None):
        if past is not None:
            return SimpleNamespace(past_key_values=[tuple(torch.cat((z,z[:,:,-1:]),2) for z in pair)
                                                    for pair in past])
        cache = []
        for i in range(28):
            mod = SimpleNamespace(layer_idx=i,is_causal=True,num_key_value_groups=7)
            q,k,v = x.repeat_interleave(7,1),x.clone(),x.roll(1,-1)
            cache.append((k,v))
            fn = op.engine.ALL_ATTENTION_FUNCTIONS[op.engine.ATTENTION_NAME]
            out = fn(mod,q,k,v,scaling=128**-.5)[0]
            x = x+out.transpose(1,2)[:,::7]*.125
        return SimpleNamespace(past_key_values=cache,x=x)


def dose(trace):
    return np.frombuffer(base64.b64decode(trace["dose"],validate=True),dtype="<f4").reshape(28,28,4)


class Intercell(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lm = SimpleNamespace(text=Causal(),n_layers=28)
        rng = torch.Generator().manual_seed(711)
        cls.x = torch.randn(1,4,120,128,generator=rng,dtype=torch.bfloat16)*.25
        cls.y = cls.x.clone()
        cls.y[:,:,81:105] *= -1
        cls.p = pack(cls.x)

    def test_strict_mask(self):
        allowed,strict = op.masks("cpu")
        self.assertEqual(strict.sum(),276)
        for i in range(24):
            self.assertEqual(allowed[i].nonzero().flatten().tolist(),list(range(82+i)))
            self.assertEqual(strict[i].nonzero().flatten().tolist(),list(range(81,81+i)))

    def test_independent_row_oracle(self):
        # Explicitly construct a separate legal K/V block for every row.
        # Compare in FP32 with an arbitrary stock residual, before BF16 rounding.
        q,k,v = self.x.repeat_interleave(7,1),self.x,self.x.roll(1,-1)
        src = torch.stack([self.y[:,:,81:105],self.y.roll(1,-1)[:,:,81:105]])
        stock = q.transpose(1,2).float().clone()
        for a in op.ARMS:
            prior = None if a in ("11","00","mask") else src
            got,_,report = op.layer(stock,q,k,v,prior,a,*op.masks("cpu"))
            want = stock.clone()
            for i in range(82,105):
                def compute(kk,vv):
                    logits = (q[:,:,i:i+1].float() @ kk.float().repeat_interleave(7,1).transpose(-2,-1))
                    return ((logits*128**-.5).softmax(-1) @ vv.float().repeat_interleave(7,1))[:,:,0]
                keys,vals = k[:,:,:i+1].clone(),v[:,:,:i+1].clone()
                orig = compute(keys,vals)
                if a=="mask":
                    cols = list(range(81))+[i]
                    keys,vals = keys[:,:,cols],vals[:,:,cols]
                elif prior is not None:
                    if a!="value":
                        keys[:,:,81:i] = prior[0,:,:,:i-81]
                    vals[:,:,81:i] = prior[1,:,:,:i-81]
                want[:,i] += compute(keys,vals)-orig
            torch.testing.assert_close(got,want,atol=5e-7,rtol=0)
            self.assertTrue(report[0])
            self.assertTrue(torch.equal(got[:,:82],stock[:,:82]))
            self.assertTrue(torch.equal(got[:,105:],stock[:,105:]))

    def test_real_capture_and_live_decoding(self):
        states = {}
        for arm in op.ARMS:
            x = self.y if arm in ("00","01") else self.x
            prior = {"10":"00","01":"11","value":"00"}.get(arm)
            with op.mixed(self.lm,self.p,arm,states[prior]["kv"] if prior else None) as trace:
                out = self.lm.text(x)
                self.lm.text(past=out.past_key_values)
            states[arm] = trace
            self.assertEqual(trace["steps"],2)
            self.assertEqual(trace["edges"],list(range(24)))
            self.assertTrue(trace["cache_checked"] and trace["checked"] and trace["unchanged"])
            d = dose(trace)
            if arm in op.ANCHORS:
                self.assertTrue(torch.equal(out.x,self.lm.text(x).x))
                self.assertTrue((d[:,:,2:]==0).all())
                self.assertEqual(sum(trace["changed"]),0)
            else:
                endpoint = states["00" if arm=="01" else "11"]
                self.assertEqual(trace["initial"],endpoint["initial"])
                self.assertEqual(trace["first"],endpoint["first"])
                self.assertTrue((d[:,:,3]>0).any())
                self.assertEqual(trace["prior"],states[prior]["live"] if prior else None)
            if arm=="value":
                self.assertTrue((d[:,:,0]==d[:,:,1]).all() and (d[:,:,2]==0).all())
                self.assertTrue(all(k==0 and v>0 for k,v in trace["kv_diff"]))
            if arm=="mask":
                self.assertTrue((d[:,:,1]==0).all())
                np.testing.assert_allclose(d[:,:,0],d[:,:,2],atol=2e-6)

    def test_worker_records_and_endpoint_guard(self):
        sel,donor = {"pixels":"live"},{"pixels":"donor"}
        alt = pack(self.y)
        bounds = op.ops.boundaries(self.p)
        def measure(lm,b,q,s,m,ledger):
            out = lm.text(b.embeds.transpose(1,2))
            return dict(input={"length":120},answer={"steps":1},selection=s,
                        scores=[float(out.x[:,:,105:].sum())],margin=0.)
        base = measure(self.lm,self.p,None,sel,None,None)
        with op.ops.capture(self.lm,alt) as d:
            other = measure(self.lm,alt,None,donor,None,None)
        with op.ops.capture(self.lm,self.p) as live:
            measure(self.lm,self.p,None,sel,None,None)
        source = dict(selection=donor,kv=d["hashes"],steps=1)
        common = dict(parent={},source=source,bounds=bounds,trace={"live":live["hashes"]})
        parents = {("111","base","q"):(dict(base,**common),{}),
                   ("000","base","q"):(dict(other,**common,selection=sel,
                                             ordinary=worker.k7.response(other)),{})}
        rows = {}
        store = SimpleNamespace(has=lambda *key:key in rows,put=lambda k,r:rows.update({k:r}))
        args = (self.lm,"ad",dict(question_id="q"),"base",(self.p,sel,alt,donor),
                base,{},{},parents,store,"fp",SimpleNamespace(add=lambda **kw:None))
        with patch.object(worker.k7,"measure",measure):
            worker.question(*args)
            self.assertEqual(list(rows),[(a,"base","q") for a in op.ARMS])
            for (a,m,q),record in rows.items():
                self.assertEqual(record["selection"],donor if a in ("00","01") else sel)
                self.assertEqual(record["source"],source)
                self.assertEqual(record["replay"],a in op.ANCHORS)
                self.assertNotIn("kv",record["trace"])
            parents["111","base","q"][0]["trace"]["live"] = ["stale","cache"]
            with self.assertRaisesRegex(ValueError,"K7 answer or KV"):
                worker.question(*args)

    def test_fail_closed(self):
        with self.assertRaisesRegex(ValueError,"unexpected arm"):
            with op.mixed(self.lm,self.p,"10"):
                pass
        with self.assertRaisesRegex(ValueError,"non-live"):
            with op.mixed(self.lm,self.p,"11"):
                r = self.lm.text(self.x)
                r.past_key_values[12][0][:,:,83].zero_()
                self.lm.text(past=r.past_key_values)
        self.assertIs(op.engine.ALL_ATTENTION_FUNCTIONS[op.engine.ATTENTION_NAME],op.engine._attention)
        self.assertFalse(self.lm.text._forward_hooks)


if __name__=="__main__":
    unittest.main()
