import unittest
import torch
from e002.inc_menu import compare, group
from e002.inc_weight import correction
from e002.inc_weight_retry import inspect
from e002.inc_context import context_rows
from e002.features import TAPS
from e002.scoring import NONE


class Menu(unittest.TestCase):
    def test_reordered_semantic(self):
        q=dict(product="cap",role="visible",kind="location",question_id="q",prefix="x",
               menu=dict(A="upper-left",B="lower-right",C=NONE),truth_semantic="upper-left",truth_letter="A")
        z=dict(V_location_pred="A",V_location_truth="A",V_location=1,V_location_tie=0,
               V_location_gate=1,product="cap",pair_id="p",camera="C1",location_rank1=1)
        y=dict(z,V_location_truth="C",V_location_pred="C")
        d=dict(product="cap",v_loc="lower-right")
        same=compare(q,"AK",z,y,d)
        self.assertEqual(same["both"],1)
        self.assertEqual(same["grid_loss"],1)
        self.assertEqual(same["same_letter"],0)
        other=compare(q,"AK",z,dict(y,V_location_pred="A",V_location=0),d)
        self.assertEqual(other["loss"],1)
        self.assertEqual(other["change_concrete"],1)
        self.assertEqual(other["same_letter"],1)
        self.assertEqual(list(group([other],["kind","side"]))[0]["both"],0)
        with self.assertRaises(AssertionError):
            list(group([same,other],["kind","side"]))

    def test_context(self):
        x=dict(dev=torch.randn(len(TAPS),576),z=torch.randn(576,10))
        core=set(context_rows("core12",x,"a").tolist())
        self.assertEqual(len(core),12)
        for key in ["frame12",*[f"rand12_{i}" for i in range(1,5)]]:
            a=context_rows(key,x,"a")
            self.assertEqual(len(set(a.tolist())),24)
            self.assertTrue(core.issubset(set(a.tolist())))
            self.assertTrue(torch.equal(a,context_rows(key,x,"a")))


class Multiplicity(unittest.TestCase):
    def test_correction(self):
        q,k,v=torch.randn(3,2,13,4,generator=torch.Generator().manual_seed(21)).bfloat16()
        ref=torch.tensor([2,3,4])
        delta,_,_,_=correction(q,k,v,ref,.5,1.)
        self.assertFalse(delta.any())
        for odds in (4.,9.,36.,.25,1./36.):
            delta,p0,p1,err=correction(q,k,v,ref,.5,odds)
            self.assertLess(float(err),2.e-5)
            self.assertTrue(((p1-p0)*(odds-1.)>0).all())
            stats=inspect(q,k,ref,.5,odds,p0,p1)
            self.assertLess(stats["observed"],2.e-5)
            self.assertLess(stats["ideal_check"],1.e-10)
            self.assertEqual(tuple(delta.shape),(8,2,4))
