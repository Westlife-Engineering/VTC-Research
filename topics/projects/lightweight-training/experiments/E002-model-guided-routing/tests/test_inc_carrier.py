"""A10 uses complete disjoint donor cycles and retains original M-RoPE sites."""
from types import SimpleNamespace
import unittest

import torch

from e002 import inc_carrier as w, inc_carrier_check as c, inc_native
from e002.config import IMAGE_TOKEN, VISION_START, VISION_END
from e002.lm import LM
from e002.runlog import tensor_digest


class Carrier(unittest.TestCase):
    def test_disjoint_cycles(self):
        rows=[dict(pair_id=f"{j}-{i}",product="p",camera=j) for j in (1,2) for i in (3,0,2,1)]
        expected=c.controls({r["pair_id"]:r for r in rows})
        self.assertEqual(w.neighbors(list(reversed(rows))),expected)
        self.assertEqual(expected["1-3"],("1-0","1-2"))
        with self.assertRaises(ValueError):
            w.neighbors(rows[:2])
        with self.assertRaises(ValueError):
            w.neighbors(rows+[rows[0]])

    def test_transplant_and_layout(self):
        g=torch.Generator().manual_seed(19)
        z={a:torch.randn(576,8,dtype=torch.bfloat16,generator=g) for a in "VNT"}
        cells={k:sorted(torch.randperm(576,generator=g)[:12].tolist()) for k in "VNB"}
        prior={a:x.clone() for a,x in z.items()}
        lm=object.__new__(LM)
        lm.vl=SimpleNamespace(get_input_embeddings=lambda:lambda x:torch.zeros((*x.shape,8),dtype=torch.bfloat16))
        lm.device=torch.device("cpu")
        lm.text_spans=lambda ids,prompt:None
        ids=torch.tensor([[0]*14+([VISION_START]+[IMAGE_TOKEN]*576+[VISION_END])*2+[0]*38])
        pos=c.positions(c.GRID,c.GRID,56)
        hashes=c.hashes(z,cells)
        for ref,mask,mode in w.DESIGN:
            core=None if mask=="all" else torch.tensor(cells[mask])
            vals,indices=w.construct(z,mode,core)
            self.assertEqual(tensor_digest(vals),hashes[mask,mode])
            if len(mode)==1:
                self.assertEqual(indices.tolist(),cells[mask])
            elif mask!="all":
                self.assertEqual(int((vals!=z[mode[1]]).any(1).sum()),12)
                self.assertEqual(int((vals!=z[mode[0]]).any(1).sum()),564)
            a=torch.arange(576)
            if ref=="pool":
                a=a.reshape(24,24)[::6,::6].flatten()
            packed=inc_native.assemble(SimpleNamespace(lm=lm),{"body":"test"},ids,pos,
                                       (z["T"][a],a,vals,indices,{}))
            self.assertTrue(torch.equal(packed.pos,c.positions(a,indices,56)))
        for k in prior:
            self.assertTrue(torch.equal(prior[k],z[k]))

    def test_endpoints(self):
        self.assertEqual(len(set(w.DESIGN)),54)
        self.assertEqual(sum(w.native_endpoint(m,z,b) is not None for b,m,z in w.DESIGN),10)
        self.assertIsNone(w.native_endpoint("N","v","pool"))
        self.assertIsNone(w.native_endpoint("B","n","full"))
        self.assertEqual(w.native_endpoint("N","n","full"),"core12.full")
        self.assertEqual(w.native_endpoint("all","TT","pool"),"pp.pool")

    def test_angle(self):
        z=torch.eye(3)
        self.assertTrue(torch.allclose(c.angle(z,2*z),torch.zeros(3,dtype=torch.double)))
        self.assertTrue(torch.allclose(c.angle(z,z.roll(1,0)),torch.full((3,),torch.pi/2,dtype=torch.double)))
        with self.assertRaises(AssertionError):
            c.angle(z,torch.zeros_like(z))
