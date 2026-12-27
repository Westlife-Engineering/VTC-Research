"""Synthetic preflight for the actual U31 route with real width and a 10-image support."""
import unittest
from types import SimpleNamespace as NS
import numpy as np
import torch
import partner_router as p
from test_prefix_router import product_fixture


class Path(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        bank,entry,cls.prompt=product_fixture()
        bank.normal=np.random.default_rng(9).uniform(.1,.3,(bank.n,4,576)).astype(np.float32)
        cls.obj=p._Host(bank,p.ARMS[0],entry=entry)
        cls.old=p.u._Host(bank,"u20_device",entry=entry)
        cls.ref=p.u.live._Host(bank,p.PARENT)

    def test_interface(self):
        self.assertEqual(self.obj.resident_bytes,self.ref.resident_bytes)
        self.assertEqual(self.obj.signature,self.old.signature)
        self.assertEqual(self.obj.metadata["mode"],p.ARMS[0])
        with self.assertRaises(KeyError):p.needs("u20_device")

    def check(self,x,scope,branch):
        order,info=self.obj.pick(x,inspect=True)
        direct,truth=self.ref.pick(x,inspect=True)
        old,previous=self.old.pick(x,inspect=True)
        np.testing.assert_array_equal(order,direct)
        np.testing.assert_array_equal(order,old)
        for name in ("branch","action","tracks","x","steps","residual_used","local_used"):
            self.assertEqual(info[name],truth[name])
        for name in ("bank_bytes","suffix_uploaded","sparse","checked_cells","prefix_maps_sha","saved_bytes"):
            self.assertEqual(info[name],previous[name])
        k,j=(len(info[name]) for name in ("checked_cells","partner_cells"))
        self.assertEqual(info["pair_count"],(8*576+2*(k+j+576*(scope=="full")))*3*4*2304)
        self.assertEqual(info["signal_scope"],scope)
        self.assertEqual(info["branch"],branch)
        self.assertFalse(set(info["partner_cells"]).intersection(info["checked_cells"]))
        self.assertEqual(info["partner_cells"],sorted(set(info["partner_cells"])))
        self.assertEqual(info["fallback"],scope=="full")
        if j:
            self.assertEqual(np.shape(info["partner_sparse"]),(3,4*j))
            self.assertLessEqual(info["signals"]["second_lower"],truth["signals"]["gate_value"]+p.u.GAP)
            self.assertGreaterEqual(info["signals"]["second_upper"],truth["signals"]["gate_value"]-p.u.GAP)
        else:self.assertIsNone(info["partner_sparse"])
        if scope=="full":
            self.assertEqual(info["maps_sha"],truth["maps_sha"])
            self.assertEqual(info["signals"]["gate_value"],truth["signals"]["gate_value"])
        return info

    def test_prefix(self):
        self.check(self.prompt,"prefix","L")

    def test_pair(self):
        other={i:torch.roll(x,12,1) for i,x in self.prompt.blocks.items()}
        self.check(NS(**{**vars(self.prompt),"blocks":other}),"pair","H")

    def controlled(self,center,scope,branch):
        saved=[(h,h.fit) for h in (self.obj,self.old,self.ref)]
        try:
            for h,_ in saved:
                h.fit=dict(layers=(np.zeros((1,4,1)),np.ones((1,4,1))),
                           mad=(np.array([center]),np.array([.0001])))
            return self.check(self.prompt,scope,branch)
        finally:
            for h,fit in saved:h.fit=fit

    def test_second(self):
        row=self.controlled(.003,"partners","L")
        self.assertEqual(len(row["partner_cells"]),574)

    def test_full(self):
        row=self.controlled(-.0001,"full","L")
        self.assertEqual(len(row["partner_cells"]),574)

    def test_sparse_intervals(self):
        rng=np.random.default_rng(991)
        fit=self.obj.fit
        for count in (1,4,99,574):
            pre=rng.uniform(.1,.7,(3,576,4)).astype(np.float32)
            exact=rng.uniform(.1,.7,(3,576,4)).astype(np.float32)
            high=np.zeros((4,576))
            high[0]=rng.random(576)
            high[1:]=(1-pre).max(2)
            original=high.copy()
            low=high.copy();low[1:]=0
            cells=np.sort(rng.choice(576,count,replace=False))
            left,right=p.tighten(low,high,cells,pre[:,cells].reshape(3,-1),exact[:,cells].reshape(3,-1),fit)
            truth=original.copy()
            truth[1:]=(1-np.maximum(pre,exact)).max(2)
            v=p.u.bound(truth,fit)
            self.assertLessEqual(left,v+p.u.GAP)
            self.assertGreaterEqual(right,v-p.u.GAP)
            self.assertTrue(np.all(low<=truth) and np.all(truth<=high))
            self.assertTrue(np.all(high<=original))


if __name__=="__main__":unittest.main()
