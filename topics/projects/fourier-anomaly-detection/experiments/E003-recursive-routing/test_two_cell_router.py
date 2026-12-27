"""U20 CPU path tests. Tiny merger width, real BF16 patch tensor dimensions."""
import unittest
import numpy as np
import torch
from types import SimpleNamespace as NS
import two_cell_router as u
from test_prefix_router import product_fixture


class Route(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        bank,entry,cls.p=product_fixture()
        bank.normal=np.random.default_rng(9).uniform(.1,.3,(bank.n,4,576)).astype(np.float32)
        cls.bank=bank
        cls.hosts=[u._Host(bank,arm,entry=entry) for arm in u.ARMS]
        cls.live=u.live._Host(bank,u.PARENT)

    def test_anchors(self):
        self.assertEqual([h.new_statistic_bytes for h in self.hosts],[3*10*2304*1280*2+16,0,0])
        for arm,h in zip(u.ARMS,self.hosts):
            self.assertEqual(u.needs(arm),u.live.needs(u.PARENT))
            self.assertEqual(h.resident_bytes,self.live.resident_bytes)
            self.assertEqual(h.metadata["statistic_bytes"],80)
            self.assertEqual(h.metadata["guard"],2.**-11)
        with self.assertRaises(KeyError):
            u.needs("unsafe")

    def test_guard(self):
        self.assertEqual(u.decision(u.T,u.T),"?")
        self.assertEqual(u.decision(0,u.T-u.GAP),"?")
        self.assertEqual(u.decision(u.T+u.GAP,u.T+1),"?")
        self.assertEqual(u.decision(u.T+.001,100),"H")
        self.assertEqual(u.decision(-100,u.T-.001),"L")
        with self.assertRaises(AssertionError): u.decision(2,0)
        with self.assertRaises(AssertionError): u.decision(np.nan,0)

    def test_interval(self):
        g=np.random.default_rng(11)
        fit=self.hosts[0].fit
        for _ in range(30):
            sim=g.uniform(-1,1,(3,576,4)).astype(np.float32)
            fields=np.empty((4,576),np.float32)
            fields[0]=g.uniform(0,.20,(576,))
            fields[1:]=(1-sim).max(2)
            ids=u.nominate(fields,fit)
            self.assertEqual(len(set(ids)),2)
            exact=g.uniform(-1,1,sim.shape).astype(np.float32)
            pre=sim[:,ids,:].reshape(3,8)
            sparse=exact[:,ids,:].reshape(3,8)
            entire=fields.copy()
            entire[1:]=(1-np.maximum(exact,sim)).max(2)
            v=u.bound(entire,fit)
            for sign in (-1,1):
                lo,hi=u.interval(fields,ids,pre,sparse+sign*u.ERR,fit)
                self.assertLessEqual(lo,v+u.GAP)
                self.assertGreaterEqual(hi+u.GAP,v)
                self.assertLessEqual(hi,u.bound(fields,fit)+u.GAP)

    def check_path(self,p,branch,scope):
        path,truth=self.live.pick(p)
        for h in self.hosts:
            order,row=h.pick(p,inspect=True)
            np.testing.assert_array_equal(path,order)
            for k in ("branch","action","tracks","x","steps","residual_used","local_used"):
                self.assertEqual(row[k],truth[k])
            self.assertEqual(row["branch"],branch)
            how=scope if h.arm!="u20_prefix" or scope=="prefix" else "full"
            self.assertEqual(row["signal_scope"],how)
            self.assertEqual(row["saved_bytes"]+row["bank_bytes"],truth["bank_bytes"])
            self.assertEqual(row["host_query_bytes"],61440*int(h.arm=="u20_host" and scope!="prefix"))
            self.assertEqual(row["suffix_uploaded"],how=="full" or (h.arm=="u20_device" and how=="pair"))
            if scope=="prefix":
                self.assertEqual(row["checked_cells"],[])
            elif h.arm!="u20_prefix":
                self.assertEqual(len(row["checked_cells"]),2)
                self.assertEqual(np.shape(row["sparse"]),(3,8))
            if how=="full":
                self.assertEqual(row["signals"]["gate_value"],truth["signals"]["gate_value"])

    def test_low(self):
        self.check_path(self.p,"L","prefix")

    def test_high(self):
        blocks={i:torch.roll(x,12,1) for i,x in self.p.blocks.items()}
        self.check_path(NS(**{**vars(self.p),"blocks":blocks}),"H","pair")

    def test_fallback(self):
        # Choose a synthetic classification boundary strictly between the
        # complete risk and a still-loose, two-cell-updated upper bound.
        oldfit=self.hosts[0].fit
        oldval=self.live.fit
        restore=[h.fit for h in self.hosts]
        layers=(np.zeros((1,4,1)),np.ones((1,4,1)))
        fit=dict(layers=layers,mad=(np.array([.003]),np.array([.0001])))
        try:
            self.live.fit=fit
            for h in self.hosts:h.fit=fit
            self.check_path(self.p,"L","full")
        finally:
            for h,f in zip(self.hosts,restore):h.fit=f
            self.live.fit=oldval


if __name__=="__main__":
    unittest.main()
