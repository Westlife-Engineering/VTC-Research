import math
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from control import digest
import raw_logits as rl
import raw_verify as rv


class Readout(unittest.TestCase):
    def test_bf16(self):
        for x in (0.,1.,-8.125,20.5,2.**-133):
            self.assertTrue(rv.is_bf16(x))
        for x in (8.03125,1+2.**-52,1e50,math.inf,-math.inf,math.nan,2.**-134):
            self.assertFalse(rv.is_bf16(x))

    def test_verify(self):
        selected=list(range(192))
        sig=dict(id="a",role="A",sha256="im",signature="si",cache_sha="ca")
        g=dict(yes=-.25,no=-1.,score=.75,arms=["a","b"],position_hash="pos")
        row=dict(**sig,groups=[dict(**g,selected=selected)])
        x=dict(**sig,groups=[dict(**g,selection=digest(selected),raw_yes=16.,raw_no=15.25,raw=.75)])
        rv.check_record(x,row,sig,g["arms"])
        for key,v in (("selection","z"),("arms",["a"]),("raw",1.),("raw_yes",15.001),("position_hash","p"),
                      ("score",.750000000001)):
            obj=deepcopy(x)
            obj["groups"][0][key]=v
            with self.assertRaises(AssertionError):
                rv.check_record(obj,row,sig,g["arms"])

    def test_partition(self):
        items=[dict(id=str(i),dataset="A",product=str(i%5)) for i in range(37)]
        reader=SimpleNamespace(count=lambda sid:int(sid)%8+1)
        groups=[rv.partition(items,reader,i,8) for i in range(8)]
        self.assertCountEqual([x for g in groups for x in g],items)
        sizes=[sum(reader.count(x["id"]) for x in g) for g in groups]
        self.assertLessEqual(max(sizes)-min(sizes),8)

    def test_head_capture(self):
        # A zero-stride view exercises the full head shape without allocating a model.
        x=torch.zeros(152064,dtype=torch.bfloat16)
        x[9454],x[2753]=15.0,13.5
        model=SimpleNamespace(lm_head=torch.nn.Identity())
        host=SimpleNamespace(model=model)
        def fake(h,p,k,audit=False):
            result=h.model.lm_head(x.expand(1,229,-1))
            self.assertEqual(result.data_ptr(),x.data_ptr())
            if audit:
                self.assertFalse(model.lm_head._forward_hooks)
            return (1.5,-.25,-1.75,torch.zeros(1))
        with patch.object(rl,"score",side_effect=fake):
            data=rl.observed(host,None,None,True)
            self.assertEqual((data["raw_yes"],data["raw_no"],data["raw"]),(15.,13.5,1.5))
        with patch.object(rl,"score",side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                rl.observed(host,None,None,False)
        self.assertFalse(model.lm_head._forward_hooks)


if __name__=="__main__":
    unittest.main()
