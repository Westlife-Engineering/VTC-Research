from types import SimpleNamespace
import unittest
import numpy as np
import torch
import joint_router as r
import tempfile
from pathlib import Path


class TestRouter(unittest.TestCase):
    def test_oracle(self):
        g=np.random.default_rng(387)
        for features in (g.normal(size=(576,47)).astype("f"),np.ones((576,12),dtype="f")):
            features/=np.sqrt(np.sum(features**2,axis=1))[:,None]
            f=SimpleNamespace(a=torch.from_numpy(g.random(576,dtype="f")),gram=features@features.T)
            for k in (72,192):
                audit,trace=r.pick(f,r.CHECK,k)
                for arm,mode in r.MODES.items():
                    order,q=r.pick(f,arm,k)
                    self.assertEqual(trace["checks"][mode]["ordered"],r.row_signature(order))
                    self.assertTrue(all(trace["checks"][mode][z]==q[z] for z in (*r.LIMIT,"first_score","last_score")))
                    if mode=="joint":
                        np.testing.assert_array_equal(audit,order)
                    again,small=r.evaluate(f,arm,k,False)
                    self.assertEqual(set(small),{"action","steps","branch","x"})
                    np.testing.assert_array_equal(order,again)

    def test_endpoints(self):
        import arm_checks
        g=np.random.default_rng(42)
        x=g.normal(size=(576,23)).astype("f")
        f=SimpleNamespace(a=torch.from_numpy(g.random(576,dtype="f")),gram=x@x.T)
        selections={}
        for arm in [*r.MODES,r.CHECK]:
            order,q=r.pick(f,arm,192)
            row={k:"v" for k in (*arm_checks.VISUAL,*arm_checks.EVIDENCE)}
            row.update(arm=arm,**q,order=order.tolist(),selected=sorted(order.tolist()))
            selections[arm]=row
        a=selections["j12_joint"]
        parent={"ag":dict(a,arm="ag"),"merger-only":dict(a,arm="merger-only")}
        selections["ag"]=parent["ag"]
        r.check_one(selections,parent,192)
        r.check_one({a:selections[a] for a in r.MODES},parent,192)
        selections["j12_diverse"]["a_gt_d"]+=1
        with self.assertRaises(AssertionError):
            r.check_one(selections,parent,192)

    def test_budget(self):
        for a in [*r.MODES,r.CHECK]:
            self.assertEqual(r.needs(a),((),("merger",)))
        with self.assertRaises(AssertionError):
            r.needs("bad")
