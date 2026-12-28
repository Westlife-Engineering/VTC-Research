"""Synthetic Z7 diagnosis. Does not import the GPU implementation or load any panel."""
import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from lt import context_field_probe as z7


def fake(tile,template,mode):
    if mode=="identity":
        return tile
    t=tile.double()
    return (t.norm(dim=1,keepdim=True)*F.normalize(F.normalize(t,dim=-1)+template.double(),dim=-1)).float().bfloat16()


class FieldProbe(unittest.TestCase):
    def test_no_support_or_query_target_in_edit(self):
        rng=torch.Generator().manual_seed(771)
        x=torch.randn(256,5,8,generator=rng)
        tile=x[:,0].bfloat16()
        template=x[:,1].contiguous()
        head=dict(weight=np.eye(8,2),bias=np.zeros(2))
        row=dict(group_id="g",view_id="v",support_view_ids=["s"],category="p",visibility="normal")
        edits=z7.edits(tile,template,fake)
        with patch.object(z7.z6,"load_head",return_value=head):
            results=[list(z7.case(row,1,[*range(64)],tile,x[:,i].bfloat16(),x[:,i+1].bfloat16(),edits))
                     for i in (2,3)]
        for a,b in zip(*results,strict=True):
            if a["mode"]!="whole":
                self.assertEqual(a["signature"],b["signature"])
                self.assertEqual(a["held_G_quad"],b["held_G_quad"])
                self.assertNotEqual(a["cos_whole"],b["cos_whole"])
        with self.assertRaisesRegex(ValueError,"oracle"):
            z7.edits(tile,template,lambda z,t,m:z)

    def test_endpoint_drift(self):
        r=dict(group="g",view="v",reference="r",panel="dev1",product="p",state="visible",mode="whole",
               scope="TW64",fold=0,signature="a",cos_ref=.4,angle_mismatch=22.)
        z7.verify(r,dict(r,angle_mismatch=42.))
        for bad in (dict(signature="new"),dict(cos_ref=.5),dict(fold=2),dict(reference="other")):
            with self.assertRaises(ValueError):
                z7.verify(r,dict(r,**bad))

    def test_cross_pairs_by_id(self):
        points=[]
        old={}
        keys=("cos_whole","cos_ref","advantage","relative_error","edit_degrees","held_G_quad",
              "held_L_quad","held_prefer_G","held_whole_mse","held_G_mse","held_L_mse")
        for i in range(18):
            for scope in ("TW64","grid256"):
                for mode in z7.z6.MODES[1:]:
                    points.append(dict(view=i,product=i//6,scope=scope,mode=mode,panel="dev"+str(1+i%2),
                                       state=("visible","normal","invisible")[i%3],**dict.fromkeys(keys,i+3.)))
                    old[i,mode,scope]=dict.fromkeys(keys,i)
        result=list(z7.cross(points[::-1],old,20,22))
        self.assertEqual(len(result),2*7*6*len(keys))
        for r in result:
            self.assertEqual((r["low"],r["delta"],r["high"]),(3.,3.,3.))
            self.assertEqual(r["products_up"],3)


if __name__=="__main__":
    unittest.main()
