"""Synthetic L8 tests. No tokenizer, model, GPU or image assets."""
from __future__ import annotations

import copy
import unittest

import torch

from e002 import inc_slot_content as w, inc_slot_content_check as c
from e002.inc_ablate_check import positions
from e002.runlog import tensor_digest


class Controls(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(17)
        def rows(n):
            return torch.randn(n,16,generator=g).bfloat16()
        self.r,self.q,self.own,self.other = rows(576),rows(576),rows(100),rows(100)
        self.data = w.routes(dict(ref={"z":self.r},qry={"z":self.q},cmp_ref=self.own),self.other)
        self.index = {"r":("rp",tensor_digest(self.r),tensor_digest(self.own)),
                      "o":("op","otherraw",tensor_digest(self.other))}
        self.template = "t",56,16,0
        self.group = {}
        for a,(rv,ri,qv,qi,s) in self.data.items():
            pos = positions(ri.tolist(),qi.tolist(),56)
            sel = dict(s,template_sha256="t",pos_sha256=tensor_digest(pos),endpoint=int(pos.max()),
                       support="R1",support_view_id="r",ref_pixels="rp",query_pixels="qp",
                       embeds_sha256=tensor_digest(torch.cat([rv,qv])))
            if a.endswith("-cross"):
                sel.update(donor="o",donor_pixels="op")
            inp = dict(rows_ref=len(ri),rows_query=len(qi),length=1308,text_tokens=56,stem_tokens=16,
                       option_tokens=0,query_index="all")
            self.group[a] = dict(selection=sel,input=inp)

    def test_donor_constraints(self):
        rows = {f"{p}{i}":dict(label="R1",product=p,camera=f"C{i}") for p in "abc" for i in (1,2)}
        rows["forbidden"] = dict(label="R2")
        lookup = w.donor_map(rows)
        self.assertEqual(lookup,w.donor_map(dict(reversed(list(rows.items())))))
        self.assertEqual(len(lookup),6)
        self.assertEqual(set(lookup),set(lookup.values()))
        for k,v in lookup.items():
            self.assertNotEqual(k[0],v[0])
            self.assertNotEqual(k[1],v[1])
        with self.assertRaises(ValueError):
            w.donor_map({"a1":rows["a1"],"b1":rows["b1"],"a2":rows["a2"]})

    def test_raw_grid_and_positions(self):
        self.assertEqual(len(self.data),8)
        centers = [int((i+.5)*2.4) for i in range(10)]
        self.assertEqual(w.GRID,tuple(24*y+x for y in centers for x in centers))
        for a,(r,ri,q,qi,s) in self.data.items():
            b = s["comparison"]
            self.assertEqual(ri.tolist(),list(range(576+100*int(b[0]))))
            self.assertEqual(qi.tolist(),list(range(576+100*int(b[1]))))
            self.assertTrue(torch.equal(r[:576],self.r))
            self.assertTrue(torch.equal(q[:576],self.q))
            tail = (r if b=="10" else q)[576:]
            if a.endswith("-grid"):
                self.assertLess(float((tail.float().norm(dim=1)/self.own.float().norm(dim=1)-1).abs().max()),.005)
                source = self.r[list(w.GRID)]
                self.assertGreater(float(torch.nn.functional.cosine_similarity(tail.float(),source.float()).min()),.9999)
            elif a.endswith("-cross"):
                self.assertTrue(torch.equal(tail,self.other))
            elif a.endswith("-roll"):
                self.assertTrue(torch.equal(tail,torch.cat([self.own[63:],self.own[:63]])))
            else:
                self.assertTrue(torch.equal(tail,self.own))
        self.assertEqual(len(c.verify_inputs(self.group,self.template,"r","o",self.index)),3)

    def test_invalid_sources_and_dose(self):
        for name,change in (("cross",{"donor":"r"}),("roll",{"pos_sha256":"moved"}),
                            ("grid",{"comparison_hashes":[None,tensor_digest(self.own)]}),
                            ("roll",{"raw_hashes":["a","b"]})):
            group = copy.deepcopy(self.group)
            group["ad-slot01-"+name]["selection"].update(change)
            with self.assertRaises(ValueError):
                c.verify_inputs(group,self.template,"r","o",self.index)
        with self.assertRaises(ValueError):
            w.blocks(self.r,self.own,self.own)
        with self.assertRaises(ValueError):
            w.blocks(self.r*0,self.own,self.other)

    def test_gate_and_interaction(self):
        original = {"p":dict(t10=.5,t5=1.)}
        cases = {"p":dict(v=1.,n=.5,t10=0.,t5=0.)}
        self.assertEqual(c.fix_gates(cases,original),dict(fixed_hit10=1,fixed_fp10=0,fixed_hit5=0,fixed_fp5=0))
        columns = ("C","D","v","n","rank","both_binary","V_binary","N_binary","fixed_hit10","fixed_fp10","hit10","fp10")
        results = {a:{"p":dict.fromkeys(columns,0.)} for a in self.data}
        results["ad-slot10"]["p"]["C"] = 1.
        results["ad-slot01-grid"]["p"]["C"] = 2.
        row, = [z for z in c.effects(results) if z["content"]=="grid" and z["metric"]=="C"
                and z["contrast"]=="(10-01)-(base10-base01)"]
        self.assertEqual(row["mean"],-3.)


if __name__=="__main__":
    unittest.main()
