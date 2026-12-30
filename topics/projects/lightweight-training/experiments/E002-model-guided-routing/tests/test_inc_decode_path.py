"""C2. Real prefill layer hooks on a deterministic CPU decoder."""
from collections import Counter
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

from e002 import inc_decode_path as w, inc_decode_path_check as check
from e002.lm import TOP


class Block(nn.Module):
    def forward(self, x):
        # Always retain the reference. Both U rows read it, the tail reads U.
        out = x.clone()
        if x.shape[1] > 1:
            out[:, 1:3] += x[:, :1]
            out[:, -1] += x[:, 1]
        return out


class Decoder:
    def __init__(self):
        self.text = SimpleNamespace(layers=[Block() for _ in range(28)])

    def pass_through(self, x):
        for layer in self.text.layers:
            x = layer(x)
        return x

    def answer(self, pack, limit, candidates):
        assert limit == 1 and len(candidates) == 2
        a = prediction(self,pack)
        return SimpleNamespace(top=a["top"],library_token=a["library_token"],first_token=a["first_token"],
                               bf16_tie=False,scores=torch.tensor([-.5,-1.]))

    def first_logits(self, pack):
        x = self.pass_through(pack.embeds)
        return torch.arange(12, dtype=torch.float32) * x[0, -1, 0].float()


def prediction(lm, pack):
    y = lm.first_logits(pack)
    top = torch.topk(y, TOP)
    return dict(library_token=int(y.argmax()), first_token=int(y.argmax()), bf16_tie=False, top=[top.indices.tolist(), top.values.tolist()],
                steps=3, decode_ok=True, value=float(y[-1]))


def generate(lm, pack, q, sel, a, s):
    row = prediction(lm, pack)
    for _ in range(2):
        lm.pass_through(pack.embeds[:, :1])
    return dict(answer=row)


def synthetic(host, q, ids, pos, inp, sel):
    ref, _, u, _, _ = inp
    x = torch.cat([ref, u, torch.zeros_like(ref)])[None]
    p = SimpleNamespace(embeds=x, input_ids=torch.arange(4), pos=torch.arange(4), pred_row=3,
        ref_rows=torch.tensor([0]), query_rows=torch.tensor([1, 2]), stem_rows=torch.tensor([3]),
        option_rows=torch.empty(0, dtype=torch.long))
    return p, sel


class Grid(unittest.TestCase):
    def run_grid(self, first, same, anchor):
        host = SimpleNamespace(lm=Decoder(), device="cpu")
        q = dict(question_id="test",kind="binary")
        donors = {k:"view-"+k for k in w.VIEWS}
        v = torch.ones((1,3584),dtype=torch.bfloat16)
        refs = {key:(v*(j+1), (key,key)) for j,key in enumerate(w.VIEWS)}
        pixels = v.repeat(2,1)
        counts, saved = Counter(), {}
        store = SimpleNamespace(put=lambda k,v: saved.__setitem__(k[-2],v["answer"]))
        ledger = SimpleNamespace(add=counts.update)
        with patch.object(w,"packed_input",synthetic), patch.object(w,"answer_record",generate):
            result = w.one_grid(host,"ad",q,anchor,same,donors,refs,pixels,torch.arange(2),None,None,
                                "t","r",first,"fp",ledger,store)
        self.assertFalse(any(layer._forward_pre_hooks for layer in host.lm.text.layers))
        links = result["links"]
        for name,link in links.items():
            answer = saved.get(name)
            if name not in saved:
                inp = (refs[name[0]][0],None,pixels,None,None)
                answer = prediction(host.lm,synthetic(host,q,None,None,inp,None)[0])
            check.trace_check(link,name,link["origin"],answer,2,links,dict(Yes=-.5,No=-1.))
            if link["origin"] == "prefill":
                with self.assertRaises(ValueError):
                    check.trace_check(link,name,"prefill",answer,2,links,dict(Yes=-1.,No=-.5))
            if name.startswith("="):
                self.assertEqual(answer,saved[name[1:]])
            if name in w.CROSS:
                self.assertEqual(link["sample"],links[name[0]*2]["sample"])
                self.assertEqual(link["selection"],links[name[1]*2]["selection"])
        d = list(check.verify_doses("ad","i","v","t","r",result,2))
        self.assertEqual([x["changed_fraction"] for x in d],[1.0]*3)
        return result,counts,saved

    def test_clamp(self):
        result,c,a = self.run_grid(True,True,"R1")
        self.assertEqual(c,dict(replay=2,new=4,cross=6,self_repeat=4,generations=16,tokens=48))
        for flow in w.CROSS:
            self.assertEqual(a[flow]["value"],a[flow[0]*2]["value"])
            self.assertNotEqual(a[flow]["value"],a[flow[1]*2]["value"])

    def test_preexisting(self):
        for same in (True,False):
            for s in ("R1","R2"):
                z,c,a = self.run_grid(False,same,s)
                self.assertEqual(c["prefill"],1+same)
                self.assertEqual(c["generations"],11-same)
                self.assertEqual(c["cross"],6)
                self.assertNotIn("aa" if s=="R1" else "cc",a)

    def test_address_and_control_audit(self):
        z,c,a = self.run_grid(True,False,"R1")
        links = z["links"]
        for key in ("selection","sample"):
            bad = deepcopy(links["ab"])
            bad[key] = links["ba"][key]
            with self.assertRaises(ValueError):
                check.trace_check(bad,"ab","cross",a["ab"],2,links)
        z["doses"]["cd"][0][0] = 1
        with self.assertRaises(ValueError):
            list(check.verify_doses("ad","i","v","p","x",z,2))

    def test_fingerprint_and_inputs(self):
        a = [torch.ones((2,3584),dtype=torch.bfloat16) for i in range(28)]
        b = [z+1 for z in a]
        with self.assertRaises(ValueError):
            w.differences(a,b)
        with self.assertRaises(ValueError):
            w.trace_summary(a[1:],2)
        with self.assertRaises(ValueError):
            w.trace_summary(a,3)
        b[0] = a[0]
        b[4] = b[4].float()
        with self.assertRaises(ValueError):
            w.differences(a,b)

    def test_admission(self):
        for sig in ("x","y","z","alpha","beta","gamma"):
            s = w.anchor(sig)
            self.assertIn(s,("R1","R2"))
            self.assertEqual([f for f in w.FLOWS if w.reused(f,s,False)],
                             ["aa" if s=="R1" else "cc"])
            self.assertEqual([f for f in w.FLOWS if w.reused(f,s,True)],["aa","cc"])


if __name__ == "__main__":
    unittest.main()
