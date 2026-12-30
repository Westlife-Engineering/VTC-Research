"""S4-S5. Layout identities, direct reader contrasts and the original response contract."""
import unittest

import numpy as np
import torch

from e002 import inc_crop as crop, inc_crop_check as check, inc_field_stats as field, inc_context
from e002.runlog import tensor_digest


class WindowAnswerTest(unittest.TestCase):
    def test_unrelated_and_nearby_windows(self):
        cells=[0,1,24,25,95,192,222,532,575]
        ids,digest=check.layout(cells)
        offsets=[i for i in range(576) if (i//96)*6+(i%24)//4 in ids]
        compact=sorted(offsets,key=lambda i:((i//96)*6+(i%24)//4,i))
        selected=[compact.index(i) for i in cells]
        self.assertEqual(digest["selected"],tensor_digest(torch.tensor(selected)))
        mod=check.layout(cells[::-1])[1]
        self.assertEqual(digest["rows"],mod["rows"])
        self.assertNotEqual(digest["selected"],mod["selected"])
        self.assertNotEqual(digest["cells"],mod["cells"])

    def test_equivalence(self):
        u=torch.zeros(12,32,dtype=torch.bfloat16)
        d=dict(original=u,control=u.clone(),support=u+1,sparse=u+1)
        self.assertEqual(crop.aliases(d),
                         dict(original="original",control="original",sparse="sparse",support="sparse"))
        d["support"][5,0]=1.25
        d["control"][3,0]=-0.
        self.assertEqual(crop.aliases(d),{a:a for a in crop.ARMS})
        d["support"][5,3]=float("nan")
        with self.assertRaises(AssertionError):
            crop.aliases(d)

    def test_query_identity(self):
        gen=torch.Generator().manual_seed(120)
        z=torch.randn(576,32,generator=gen).bfloat16()
        layers={t:{"dev":torch.rand(576,generator=gen)} for t in (16,24)}
        x={"dev":{crop.TAPS.index(k):v["dev"] for k,v in layers.items()},"z":z}
        for route in crop.ROUTES:
            idx=crop.indices(route,layers)
            base=inc_context.route(route,x,z,None)
            self.assertTrue(torch.equal(z[idx],base[2]))
            self.assertTrue(torch.equal(idx,base[3]))

    def test_drift(self):
        z=dict(test="inc-crop",status="passed",variant="base",arm="core12.pool",support="R1",mode="sparse",
               selection=dict(row_hashes=["r","ri","q","qi"],query_cells=[],ref_anchors=[],
                              template_sha256="x",pos_sha256="p"),input={"length":84})
        parent=dict(z,selection=dict(z["selection"],pos_sha256="q"))
        with self.assertRaises(AssertionError):
            check.validate_answer(z,parent,{},dict(rows={"sparse":z["selection"]["row_hashes"]}))


class RelayTest(unittest.TestCase):
    def test_interaction(self):
        x=np.arange(6).reshape(2,3)
        terms=field.effects({"00":x,"10":2*x,"01":4*x,"11":8*x})
        for k,value in (("late",6),("early",4),("joint",7),("interaction",3)):
            np.testing.assert_array_equal(terms[k],value*x)
        with self.assertRaises(AssertionError):
            field.effects({"00":x,"01":x})

    def test_balanced(self):
        keys="abcde"
        items={k:{"product":"A" if k in "ab" else "B"} for k in keys}
        mask={k:dict(field=k!="c") for k in keys}
        take,prod,inv,weight=field.select_items(items,mask,"field")
        np.testing.assert_array_equal(take,[1,1,0,1,1])
        np.testing.assert_allclose(np.bincount(inv,weights=weight),[1,1])
        self.assertEqual(list(prod),["A","B"])
