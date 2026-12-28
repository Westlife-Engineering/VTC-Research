import os
from unittest import TestCase,skipUnless

import numpy as np
import torch

from lt import extra_content_audit as a, extra_content as op
from lt.host import slot_info


class Content(TestCase):
    def test_cycle(self):
        self.assertEqual(len(a.plan()),8)
        self.assertEqual(a.PERM,op.permutation())
        i = 0
        for step in range(48):
            i = a.PERM[i]
            self.assertEqual(i==0,step==47)

    def test_reconstruct(self):
        torch.manual_seed(1)
        z = torch.randn(256,3584,dtype=torch.bfloat16)
        ref = torch.randn_like(z)
        idx = torch.arange(0,256,4)
        q = dict(z=z[idx],idx=idx,sources=[[i] for i in idx.tolist()],meta=dict(name="wide"))
        core = dict(idx=idx[::4],z=z[idx[::4]])
        for mode in ("normal","permute"):
            changed = op.replace(q,core,ref,mode)
            old,new = slot_info([q,changed])
            old["meta"]["key_depth"] = new["meta"]["key_depth"] = a.k4.policy("core4",core["idx"].tolist())
            replacement = a.reconstruct(old,z,ref,mode)
            left,right = (dict(slots=[{},s],id=0) for s in (old,new))
            log = dict(arm="core4",logits="abc")
            a.compare((left,log),(right,log),replacement)
            with self.assertRaisesRegex(ValueError,"vocabulary"):
                a.compare((left,log),(right,dict(log,logits="xxx")),replacement)
            new["sources"][0] = [1]
            with self.assertRaisesRegex(ValueError,"content"):
                a.compare((left,log),(right,log),replacement)
            with self.assertRaisesRegex(ValueError,"original"):
                a.reconstruct(old,ref,z,mode)

    def test_contrasts(self):
        vals = np.array([2,8,5,4,2,4,1,4,2,4,7,3])
        v = {k:r-l for k,(l,r) in a.contrasts(vals)}
        self.assertEqual(v["original","","open_core"],6)
        self.assertEqual(v["original","","early_late"],1)
        self.assertEqual(v["original","normal","open_core"],4)
        self.assertEqual(v["original","normal","early_late"],4)
        self.assertEqual(v["original","permute","early_late"],-3)
        self.assertEqual(v["original","","half_interaction"],1)

    @skipUnless(os.getenv("K7_HISTORY")=="1","K4 evidence only")
    def test_k4(self):
        panels,rows,parents,data,files = a.originals()
        self.assertEqual(len(data),4)
        cache,proof = a.donors(rows,data)
        self.assertEqual(len(cache),384*2*2)
        for label,(w,b,m,j) in a.plan().items():
            d,c,_ = parents[w,b]
            self.assertEqual(j["parents"],[d.name])
            op.parent_config(dict(c,**j))
            data[w,b,m] = data[w,b,"original"]
        table = a.summarize(panels,data,2000,20261228)
        self.assertTrue(all(v["delta"]==0 for v in table["effects"] if v["minus"]))
        sections = list(a.access_strata(rows,data,proof,128,42))
        self.assertTrue(all(r["delta"]==0 for r in sections))
        self.assertEqual(sum(r["n"] for r in sections),192*4*6)
        print("replayed",a.audit_old(table["effects"],2000,20261228))
        for b in a.k1.ROUTES:
            items = [r for r in proof if r["content"]=="permute" and r["route"]==b]
            print(b,len(items),sum(r["formerly_hidden"]>0 for r in items),
                  np.mean([r["reachable"] for r in items]))
