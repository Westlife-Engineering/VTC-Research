"""Adversarial CPU checks for N8/S6. No model weights or experiment files."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from e002 import inc_corner_check as check
from e002.runlog import tensor_digest


class CornerAcceptance(unittest.TestCase):
    def test_successor_and_predecessor_with_shared_mask_guard(self):
        pairs,items = {},{}
        for i in ("d","b","c","a"):
            pairs[i] = dict(product="x",camera="C1",normal=dict(view_id=i+"n"),visible=dict(view_id=i+"v"))
            mask = np.zeros((24,24))
            mask[4 if i == "b" else 5,4] = 1
            items[i+"v"] = dict(coverage=mask)
        mapping = check.allocation(pairs,items)
        self.assertEqual(len(mapping),32)
        for i,clear in zip("abcd",[0,0,1,1]):
            j = "abcd".index(i)
            for view in (i+"n",i+"v"):
                actual = [mapping[view,c] for c in check.CELLS]
                expected = [view,"bcda"[j]+"v","bcda"[j]+"n","dabc"[j]+"n"]
                self.assertEqual(actual,[(donor,clear) for donor in expected])
        pairs["b"]["camera"] = "C2"
        with self.assertRaisesRegex(ValueError,"block"):
            check.allocation(pairs,items)

    def test_stable_corner_count_from_global_distances(self):
        cos = np.ones(576)
        cos[[3,4,5,20,575]] = .5
        cells,g,n = check.geometry(dict(dev16=[1.]*576,dev24=[1.]*576,cos16=cos))
        self.assertEqual(cells["all28"], list(range(12)))
        self.assertEqual((g,n),(.5,2))

    def test_h7_donor_join_across_shards_and_supports(self):
        rows = []
        for s in check.SUPPORTS:
            for route in ("ad","all28"):
                for view,cell,donor in (("a","V","b"),("a","00","a"),("b","00","b")):
                    changed = float(cell != "00")
                    rows.append(dict(route=route,view_id=view,cell=cell,donor=donor,support=s,
                                     h7_inner=view,h7_corner=donor,h7_l2=changed,h7_cos=changed/2,
                                     z_fixed=s+donor,z_l2=changed,z_cos=changed/2))
        self.assertEqual(check.check_h7(rows),12)
        for bad in (dict(h7_inner="b"),dict(h7_corner="a"),dict(h7_l2=0.),dict(h7_cos=.1),
                    dict(z_l2=float("nan")),dict(z_fixed="R1a"),dict(z_cos=-.01)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                check.check_h7([dict(rows[0],**bad),*rows[1:]])
        with self.assertRaisesRegex(ValueError,"route"):
            check.check_h7([*rows,dict(rows[3],route="full",z_cos=.1)])

    def test_identical_donor_pixels_require_full_reuse(self):
        clean = dict(support="R2",view_id="v",route="fixed28",cell="00",changed=0,origin="aliases",
                     query_pixels="q",ref_pixels="r",cells_sha256="vi",anchors_sha256="ri",
                     query_sha256="Q",ref_sha256="R",g16=.25,g4_n=1,pos_sha256="p",embeds_sha256="e",
                     answer_sha256="a",m=.75,h7_corner="c",h7_inner="i",h7_l2=0.,h7_cos=0.,
                     z_fixed="Q",z_l2=0.,z_cos=0.)
        duplicate = dict(clean,cell="P")
        self.assertEqual(check.unchanged([duplicate,clean]),1)
        for drift in (dict(g16=.2),dict(origin="new"),dict(answer_sha256="b"),dict(h7_corner="other"),
                      dict(cells_sha256="other"),dict(z_l2=.1),dict(embeds_sha256="other")):
            with self.subTest(drift=drift), self.assertRaises(ValueError):
                check.unchanged([dict(duplicate,**drift),clean])

    def test_current_cell_alias_priority(self):
        sel = dict(row_hashes=["r","ri","q","qi"],template_sha256="t",pos_sha256="p",embeds_sha256="e")
        base = dict(key=["all28","00","q"],selection=sel,input={},scores={},answer={},margin=0.)
        current = dict(base,key=["all28","V","q"])
        alias = dict(base,key=["fixed28","V","q"],arm="fixed28",variant="V",parent=None,replay=False,
                     seconds=0.,alias=current["key"],reused_from=current["key"])
        prior = [base,current]
        self.assertEqual(check.origin(alias,None,None,prior,True),"aliases")
        for bad in (dict(alias=base["key"],reused_from=base["key"]),dict(answer={"changed":True}),
                    dict(selection=dict(sel,pos_sha256="moved")),dict(parent={"line":1}),dict(replay=True)):
            with self.assertRaises(ValueError):
                check.origin(dict(alias,**bad),None,None,prior,True)
        # No duplicate inference for the original fixed28, even on a shard's first pair.
        clean = dict(alias,variant="00",key=["fixed28","00","q"],alias=base["key"],reused_from=base["key"])
        self.assertEqual(check.origin(clean,None,None,[base],True),"aliases")
        with self.assertRaises(ValueError):
            check.origin(dict(clean,alias=None),None,None,[],True)

    def test_fixed_coordinates_score_and_bytes(self):
        fixed = list(range(12))
        loc = dict(line=7)
        hashes = ["a"*64,tensor_digest(torch.tensor(check.POOL)),"b"*64,tensor_digest(torch.tensor(fixed))]
        features = {"h16":"c"*64,"h24":"d"*64,"z":"e"*64}
        sel = dict(row_hashes=hashes,ref_features=features,query_features=features,embeds_sha256="f"*64,
                   ref_pixels="ref",query_pixels="mixed",ref_anchors=check.POOL,query_cells=fixed,
                   g16=.5,geometry=None,comparison="absent",support="R1",support_view_id="r",donor="d",
                   z_cells=fixed,z_source=loc,z_fixed="b"*64,h7_corner="1"*64,h7_inner="2"*64,
                   template_sha256="t",pos_sha256="p",endpoint=41)
        q = dict(question_id="q",prefix="prefix",body="?",view_id="v",small_batch=False,defect_code="OK")
        z = dict(q,status="passed",test="inc-corner",fingerprint="fp",key=["fixed28","V","q"],arm="fixed28",
                 variant="V",asked_id="q",model="qwen",support="R1",input={},selection=sel)
        def check_one(record):
            return check.check_record(record,q,"qwen","R1","r","fixed28","V","fp",SimpleNamespace(prefix="prefix"),
                                      fixed,.5,fixed,loc,dict(sha="mixed",donor="d"),"ref",{})
        with patch.object(check.gain,"coordinates",return_value=({},"t","p",41)), \
             patch.object(check.gain,"decode",return_value="read"):
            self.assertEqual(check_one(z),"read")
            for bad in (dict(g16=.75),dict(z_source={"line":8}),dict(query_cells=fixed[::-1]),
                        dict(z_fixed="1"*64),dict(comparison="off"),dict(donor="other"),
                        dict(query_pixels="original"),dict(ref_pixels="other"),dict(z_cells=fixed[::-1])):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    check_one(dict(z,selection=dict(sel,**bad)))


if __name__ == "__main__":
    unittest.main()
