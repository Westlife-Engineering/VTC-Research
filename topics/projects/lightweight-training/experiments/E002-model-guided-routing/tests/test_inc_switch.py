"""Tests for same-camera support substitution and the two distinct control hashes."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import torch

from e002 import inc_switch as s, inc_switch_check as check


class SwitchTest(unittest.TestCase):
    def setUp(self):
        gen=torch.Generator().manual_seed(42)
        self.ref=torch.randn((576,16),generator=gen).bfloat16()
        self.z=torch.randn((576,16),generator=gen).bfloat16()

    def test_slots(self):
        a=torch.arange(576).float()
        x={t:dict(dev={s.TAPS.index(k):vals for k in (16,24)},z=self.z.clone())
           for t,vals in zip(s.SUP,(a,a.roll(4)),strict=True)}
        rows,n=s.layouts(x,self.ref,"R2")
        self.assertEqual(n,8)
        for t,expected in zip(s.SUP,(list(range(564,576)),list(range(4))+list(range(568,576))),strict=True):
            ref,indices,query,cells,sel=rows[t]
            self.assertEqual(sel["query_cells"],expected)
            self.assertTrue(torch.equal(query,self.z[expected]))
            self.assertEqual(indices.numel(),16)
            self.assertTrue(torch.equal(ref,rows["R1"][0]))
            self.assertEqual(cells.numel(),12)
        x["R2"]["dev"]=x["R1"]["dev"]
        self.assertEqual(s.layouts(x,self.ref,"R1")[1],12)
        x["R2"]["z"][30,0]+=2.
        with self.assertRaises(AssertionError):
            s.layouts(x,self.ref,"R1")

    @staticmethod
    def row(t):
        offset=int(t[-1])
        sel=dict(support_view_id="img"+t,source_hash=t,row_hashes=["r"+t,"pos","q"+t,t],
                 ref_anchors=list(range(16)),query_mode="core12",query_cells=list(range(offset,offset+12)),
                 template_sha256="bin",pos_sha256="pos"+t)
        return dict(S=t,R=t,support=t,S_view="img"+t,R_view="img"+t,cache={k:k for k in s.SUP},
                    arm=s.ARM,input=dict(length=84),variant="r2" if t=="R2" else "base",selection=sel,
                    answer={},scores={},margin=1.,overlap=12)

    @patch.object(check,"join",return_value={"ok":1})
    def test_control(self,_):
        a,c=map(self.row,s.SUP)
        a["overlap"]=11
        self.assertEqual(check.verify(a,a,a,{},c),{"ok":1})
        with self.assertRaises(AssertionError):
            check.verify(dict(a,overlap=12),a,a,{},c)
        with self.assertRaises(AssertionError):
            check.verify(dict(a,cache={"R1":"R1","R2":"bad"}),a,a,{},c)
        with self.assertRaises(AssertionError):
            check.verify(a,a,a,{},a)
        b=deepcopy(a)
        b["margin"]=.75
        with self.assertRaises(AssertionError):
            check.verify(b,a,a,{},c)

    @patch.object(check,"join",return_value=True)
    def test_cross(self,_):
        a,b=map(self.row,s.SUP)
        z=dict(deepcopy(a),R="R2",R_view=b["R_view"],support="R2",variant="r2",overlap=11)
        z["selection"]["row_hashes"][:2]=b["selection"]["row_hashes"][:2]
        self.assertTrue(check.verify(z,a,b,{},b))
        for key,val in (("query_cells",b["selection"]["query_cells"]),("row_hashes",a["selection"]["row_hashes"]),
                        ("row_hashes",b["selection"]["row_hashes"]),("pos_sha256",b["selection"]["pos_sha256"])):
            bad=deepcopy(z)
            bad["selection"][key]=val
            with self.assertRaises(AssertionError):
                check.verify(bad,a,b,{},b)
        for key,val in (("S_view",b["S_view"]),("R_view",a["R_view"]),("S","R2"),("R","R1"),
                        ("variant","base"),("overlap",12),("cache",dict(R1="R1",R2="R1"))):
            with self.assertRaises(AssertionError):
                check.verify(dict(z,**{key:val}),a,b,{},b)
