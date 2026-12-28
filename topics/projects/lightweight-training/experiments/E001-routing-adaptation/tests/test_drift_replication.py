import unittest
from unittest.mock import patch

import numpy as np
import torch

from lt import drift_replication as dr


class DriftTests(unittest.TestCase):
    def test_basis_never_uses_target_even_for_risk(self):
        t = dr.md.quadrants("cpu")==1
        x = torch.arange(256,dtype=torch.float32)[:,None]
        risk = torch.flip(x[:,0],(0,))
        before = dr.bases(x,risk,t)
        outside = x[~t]
        torch.testing.assert_close(before["untrim"],outside)
        torch.testing.assert_close(before["fixed"],outside.reshape(-1,4)[:,:3].reshape(-1,1))
        torch.testing.assert_close(before["held"],outside.flip(0)[:144])
        x[t] = 1e5
        risk[t] = -1e5
        for key,y in dr.bases(x,risk,t).items():
            torch.testing.assert_close(y,before[key])

    def test_equal_risk_and_null_basis(self):
        t = dr.md.quadrants("cpu")==2
        x = torch.arange(256)[:,None]
        torch.testing.assert_close(dr.bases(x,torch.zeros(256),t)["held"],x[~t][:144])
        b = torch.zeros(192,8)
        y = dr.md.discount(torch.ones(5,8),b,dr.md.ridge(b))
        self.assertTrue(torch.equal(y,torch.zeros_like(y)))

    def test_direct_solve_and_roll(self):
        gen = torch.Generator().manual_seed(42)
        ref = torch.randn(192,32,generator=gen,dtype=torch.float64)
        x = torch.randn(8,32,generator=gen,dtype=torch.float64)
        lam = dr.md.ridge(ref)
        alt = ref.roll(16,-1)
        torch.testing.assert_close(ref@ref.T,alt@alt.T)
        for b in (ref,alt):
            v = x@b.T
            exact = .5*(v*torch.linalg.solve(b@b.T+lam*torch.eye(len(b),dtype=b.dtype),v.T).T).sum(1)
            torch.testing.assert_close(dr.md.discount(x,b,lam),exact)

    def test_n4_equivalence(self):
        gen = torch.Generator().manual_seed(33)
        def one():
            return dict(hw=(16,16),z=torch.zeros(256,4),h16=torch.randn(256,4,32,generator=gen))
        pair = dr.Routes(one(),[one()])
        source,_ = dr.md.estimate(pair)
        maps,ridge = dr.predict(pair)
        self.assertEqual(tuple(maps),dr.ARMS)
        self.assertEqual(len(ridge),12)
        for name in ("wide","innovation","held","held_channel","untrim"):
            self.assertTrue(torch.equal(source["channel" if name=="held_channel" else name],maps[name]))
        self.assertFalse(torch.equal(maps["untrim_channel"],maps["untrim"]))

    def test_identity(self):
        def make(i):
            return dict(group_id=i,object_id=i,view_id=i,image_sha256=i,category="x",camera="C1",
                        role="train",support_role="train",support_group_ids=["ref"],support_view_ids=["v"],
                        support_sha256s=["a"])
        x,y = make(0),make(1)
        dr.identity({"a":[x],"b":[y]})
        for field,bad in (("object_id",0),("support_sha256s",["bad"]),("support_group_ids",[0])):
            with self.assertRaises(AssertionError):
                dr.identity({"a":[x],"b":[dict(y,**{field:bad})]})

    def test_scoring_stable_and_grouped(self):
        rows = [dict(category=str(i),camera="C1",visibility=k,mask_pixels=int(k=="visible"),
                     loc="upper-left" if k=="visible" else None)
                for i in range(24) for k in ("visible","normal","invisible")]
        mask = np.zeros((len(rows),256))
        mask[::3,15]=1
        wide = np.zeros_like(mask)
        untrim = wide.copy()
        untrim[::3,255]=1
        tab = dict(groups=[],effects=[])
        with patch.object(dr,"DRAWS",100):
            out = dr.measure(rows,dict(wide=wide,untrim=untrim),mask,"tune",tab)
        self.assertEqual(out["wide"]["primary"][0],.5)
        self.assertEqual(out["untrim"]["primary"][0],1)
        self.assertEqual(out["wide"]["k16_tiny"][0],1)
        self.assertEqual(out["untrim"]["k16_tiny"][0],0)
        self.assertEqual(next(r["down"] for r in tab["effects"] if r["metric"]=="touch_tiny"),24)
