from collections import defaultdict
from copy import deepcopy
import os
import unittest

import numpy as np
import torch

from lt import context_audit as a


class ContextAudit(unittest.TestCase):
    def test_operator_and_dose(self):
        rng = torch.Generator().manual_seed(234)
        inputs = [torch.randn(256,88,generator=rng).bfloat16() for _ in range(3)]
        idx = torch.randperm(256,generator=rng)[:64].sort().values
        seen = set()
        for mode,z,obs,goal in a.reconstruct(*inputs,idx):
            actual = a.transfer.edit(*inputs,mode)[idx]
            self.assertTrue(torch.equal(z,actual))
            signature = a.z3.rs.signature(actual)
            seen.add(signature)
            self.assertAlmostEqual(a.verify(mode,z,obs,signature,obs),0.)
            if mode!="identity":
                self.assertLess(np.max(np.abs(obs[0]-goal)),.003)
            with self.assertRaisesRegex(ValueError,"signature"):
                a.verify(mode,z,obs,"0"*64,obs)
            with self.assertRaisesRegex(ValueError,"dose"):
                a.verify(mode,z,obs,signature,obs+.01)
        self.assertEqual(len(seen),8)

    def test_equally_distant_opponent_and_ties(self):
        g,l,peer,opposite = a.Q
        opts = [l,a.NONE,peer,g,opposite]
        q = dict(option_ids=dict(zip("ABCDE",opts)))
        p = dict(option_order=opts,pred="B",logits=[2.,4.,.5,2.,1.])
        r = a.folded(q,p,g,l)
        self.assertTrue(r["loc_blank"] and r["local_forced"])
        self.assertFalse(r["local_strict"] or r["local_actual"])
        self.assertEqual(r["local_minus_peer"],1.5)
        self.assertEqual(r["g_minus_l"],0.)
        self.assertNotIn("local_minus_peer",a.folded(q,p,g,opposite))
        self.assertNotIn("g_minus_l",a.folded(q,p,g,g))

    def test_identity_layout(self):
        q = dict(meta=dict(name="wide",k=64,hw=[16,16]),idx=list(range(64)),
                 sources=[[j] for j in range(64)],feature_sha256="0"*64)
        trace = dict(slots=[{},q],positions=["x"]*4)
        r = dict(view_id="v")
        data = defaultdict(dict)
        a.layouts(data,r,"m512","TW",deepcopy(trace))
        q["meta"]["context_transfer"] = dict(mode="identity",cos=[1.]*64,norm_ratio=[1.]*64)
        a.layouts(data,r,"m512","identity",deepcopy(trace))
        for target in ("positions","feature_sha256"):
            modified = deepcopy(trace)
            if target=="positions":
                modified["positions"][2]="y"
            else:
                modified["slots"][1][target]="1"*64
            with self.assertRaises(ValueError):
                a.layouts(data,r,"m512","identity",modified)

    def test_block_interaction(self):
        names = ["loc_hit","loc_strict","g_minus_l","local_minus_others","local_forced"]
        def entry(c,gain):
            return (c,"",names,[[0,gain]+[0]*8]*len(names))
        groups = dict(diagonal=[entry("a",1)]*8+[entry("b",0),entry("c",1)],
                      adjacent=[entry("a",0),entry("b",0)])
        r = next(a.interactions("m512",groups,40,5))
        self.assertEqual((r["products"],r["n_diagonal"],r["n_adjacent"]),(2,9,2))
        self.assertEqual(r["diagonal_minus_adjacent"],.5)

    @unittest.skipUnless(os.getenv("Z6_REPLAY"),"read registered TW, WW, Z3 and caches")
    def test_registered_history(self):
        rows,pred,data,meta = a.collect([],history_only=True)
        self.assertEqual(len(meta["runs"]),8)
        local = a.geometry(rows)
        self.assertEqual(len(local),192)
        examples = rows if os.environ["Z6_REPLAY"]=="all" else rows[:3]
        audit = list(a.doses(examples,data,preflight=True))
        self.assertEqual(len(audit),8*len(examples))
        self.assertLess(max(r["max_norm_error"] for r in audit),.005)
        # A fixture uses two registered arms to test known transition counts.
        for ad in a.END:
            for mode in a.MODES:
                pred[ad][mode] = pred[ad]["TW" if mode!="aligned" else "whole_content"]
        results = a.summarize(rows,pred,local,40,20261228)
        for ad,y in (("m512",1.521),("e1_map",1.678)):
            row = next(r for r in results["effects"] if r["group"]=="conflict" and r["adapter"]==ad
                       and r["metric"]=="g_minus_l" and r["term"]=="aligned_minus_identity")
            self.assertAlmostEqual(row["estimate"],y,places=3)
