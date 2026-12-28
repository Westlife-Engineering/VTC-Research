import unittest
import numpy as np
import torch

from lt.evidence import Comparison
from lt.host import Adapter
from lt.learn import inputs
from lt.quadrant_signal import normalized,distribute,config,FEATURES
from lt.routes import Routes


class QuadrantSignal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        gen=torch.Generator().manual_seed(41)
        def data():
            return dict(hw=(16,16),z=torch.randn(256,3584,generator=gen).bfloat16(),
                        h16=torch.randn(256,4,1280,generator=gen).bfloat16())
        cls.p=Routes(data(),[data()])
        cls.c=dict(action="eval",ref_k=[16])

    def test_scale(self):
        a=np.asarray([1.,2.,2.,3.])
        self.assertTrue(np.array_equal(normalized(a),normalized(2*a-1)))
        self.assertAlmostEqual(float(np.sum(normalized(a)**2)),4.,places=5)
        self.assertTrue(np.all(normalized([2]*4)==0.))
        with self.assertRaises(ValueError):
            normalized([1.,2.,3.,np.inf])

    def test_mapping(self):
        x=torch.arange(1.,5.)
        idx=torch.tensor([0,15,240,255])
        self.assertTrue(torch.equal(distribute(idx,x,"local"),torch.diag(x)))
        self.assertTrue(torch.equal(distribute(idx,x,"global"),x.repeat(4,1)))

    def test_counterfactuals(self):
        base=inputs(self.p,"wide",64,dict(self.c,feature="map"))[-1]
        for f in FEATURES:
            c=dict(self.c,feature=f,readout=config(f))
            x=inputs(self.p,"wide",64,c)[-1]
            self.assertEqual(x["extra"].shape,(64,13))
            self.assertTrue(torch.equal(x["extra"][:,:8],base["extra"]))
            self.assertTrue(torch.equal(x["idx"],base["idx"]))
            y=inputs(self.p,"wide",64,dict(c,quadrant_flip="x"))[-1]
            self.assertEqual(y["meta"]["preference"],[x["meta"]["preference"][i] for i in (1,0,3,2)])
            off=inputs(self.p,"wide",64,dict(c,quadrant_flip="off"))[-1]
            self.assertTrue(torch.equal(off["extra"][:,9:],x["extra"][:,9:]))
            self.assertFalse(off["extra"][:,8].bool().any())
            with self.assertRaises(AssertionError):
                inputs(self.p,"wide",64,dict(c,quadrant_flip="x",action="train"))

    def test_initial_identity(self):
        for f in ("w1_mass","w1_null"):
            base=Adapter("m512")
            m=Comparison(base,f)
            slot=inputs(self.p,"wide",64,dict(self.c,feature=f,readout=config(f)))[-1]
            out=m(slot["z"],slot["extra"])
            self.assertTrue(torch.equal(out,base(slot["z"])))
            out.float().sum().backward()
            self.assertEqual(m.content_up.weight.grad.norm().item()>0,f!="w1_null")
            self.assertGreater(m.up.weight.grad.norm().item(),0.)
            self.assertTrue(all(p.grad is None for p in base.parameters()))

