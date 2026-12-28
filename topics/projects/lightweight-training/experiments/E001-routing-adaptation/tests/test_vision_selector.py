"""Controlled single-query transfer of the public selector head."""
import importlib.util
import os
from types import SimpleNamespace
import unittest

import torch

from lt import vision_selector as vs
from lt.host import Host,make_slots
from lt.learn import inputs
from lt.routes import Routes


class Selector(unittest.TestCase):
    def test_logits_are_raw_mean(self):
        g=torch.Generator().manual_seed(42)
        z=torch.randn(24,3584,generator=g).bfloat16()
        w={a+"_proj."+b:torch.randn(shape,generator=g).bfloat16()
           for a in ("k","q") for b,shape in (("weight",(6,3584)),("bias",(6,)))}
        q,k=[torch.nn.functional.linear(z,w[a+"_proj.weight"],w[a+"_proj.bias"]) for a in ("q","k")]
        self.assertTrue(torch.equal(vs.scores(z,w),((q@k.T)/6**.5).mean(dim=1)))
        with self.assertRaises(AssertionError):
            vs.validate(w)

    def test_ties(self):
        z=torch.randn(256,8).bfloat16()
        score=torch.arange(256).bfloat16()//8
        for k in (16,64):
            q=vs.select(z,score,k)
            self.assertEqual(q["idx"].tolist(),list(range(256-k,256)))
            self.assertEqual(q["meta"]["strict"],k-8)
            self.assertEqual(q["meta"]["tied"],8)
            self.assertEqual(q["sources"],[[j] for j in q["idx"].tolist()])
            self.assertTrue(torch.equal(q["z"],z[q["idx"]]))
        score[0]=float("nan")
        with self.assertRaises(AssertionError):
            vs.select(z,score,16)

    @unittest.skipUnless(os.environ.get("LT_SELECTOR_REPLAY")=="1","needs pinned public head and train cache")
    @torch.no_grad()
    def test_released_code(self):
        self.assertEqual(vs.digest(vs.UPSTREAM),vs.SRC_HASH)
        spec=importlib.util.spec_from_file_location("release",vs.UPSTREAM)
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        scorer=module.TransformerScorer(in_features=3584,hidden_dim=1792)
        model=scorer.eval().bfloat16().requires_grad_(False)
        c=dict(action="eval",selector=vs.config(),side=448,ref_k=[16],require_cache=True,taps=[16],slots=[0])
        params=vs.load(torch.device("cpu"),c["selector"]["sha256"])
        model.load_state_dict(params,strict=True)
        host=SimpleNamespace(side=448,taps=(16,),device="cpu",hits=0,cache_dir=vs.ROOT/"cache/vision-448")
        rows=(vs.ROOT/"manifests/tune.jsonl").read_text().splitlines()
        for i in (0,1,2,3,176,381,382,383):
            row=vs.json.loads(rows[i])
            self.assertEqual(row["role"],"train")
            q=Host.features(host,row["image"],row["view_id"],row["image_sha256"],must_hit=True)
            r=Host.features(host,row["supports"][0],row["support_view_ids"][0],row["support_sha256s"][0],must_hit=True)
            pair=Routes(q,[r])
            y=model(pair.z[None])[0]
            self.assertTrue(torch.equal(y,vs.scores(pair.z,params)))
            for k in (16,64):
                ref,query=inputs(pair,"selector",k,c)
                idx=y.topk(k).indices.sort().values
                self.assertTrue(torch.equal(query["idx"],idx))
                self.assertTrue(torch.equal(query["z"],pair.z[idx]))
                self.assertTrue(torch.equal(ref["z"],make_slots(pair,"wide",k,[16])[0]["z"]))
                self.assertEqual(query["meta"]["scores"],y.tolist())
        self.assertEqual(host.hits,16)


if __name__=="__main__":
    unittest.main()
