"""Exact synthetic controls for workpiece-level R69 comparisons."""
import unittest

import numpy as np

from lt.r69_audit import branch, compare, permutation, threshold, verify_decision


class AuditTest(unittest.TestCase):
    def test_threshold(self):
        self.assertEqual(threshold({"a":[1,4],"b":[2,3]}),(2.5,1.,2.5+1.255*1.4826))
        with self.assertRaisesRegex(ValueError,"unequal"):
            threshold({"a":[1,4],"b":[2]})
        with self.assertRaisesRegex(ValueError,"zero"):
            threshold({"a":[2,2],"b":[2,2]})

    def test_inclusive_gate_and_replay(self):
        gate = dict(cut=4,sha256="a")
        self.assertEqual(branch(3.99,gate),"lf")
        self.assertEqual(branch(4,gate),"ub")
        def item(**meta):
            return dict(positions=["x"],slots=[{},dict(idx=[0],feature_sha256="abc",meta=meta)])
        items = {"r69-1s":item(cut=4,F=4,gate_sha256="a",shot=1,branch="ub"),"ub":item(branch="ub")}
        self.assertEqual(verify_decision(items,gate,1),("ub",4))
        items["ub"]["slots"][-1]["idx"] = [1]
        with self.assertRaisesRegex(ValueError,"content"):
            verify_decision(items,gate,1)
        items["r69-1s"]["slots"][-1]["meta"]["cut"] = 5
        with self.assertRaisesRegex(ValueError,"decision"):
            verify_decision(items,gate,1)

    def test_permutation_count_extremes(self):
        for k in (0,1,7,8):
            masks = permutation(8,k,100,233)
            self.assertTrue(np.all(masks.sum(1)==k))
            np.testing.assert_array_equal(masks,permutation(8,k,100,233))

    def test_mix_and_oracle(self):
        lf = np.tile([1.,1.,0.,0.],(6,1)).T
        ub = 1-lf
        high = np.array([0,0,0,1],dtype=bool)
        out = list(compare(lf,ub,high,list("abcd"),200,12,200))
        self.assertEqual(len(out),6)
        self.assertEqual([out[0][k] for k in ("gate","fixed","random","oracle","oracle_ratio")],
                         [.75,.5,.5,1,.75])
        self.assertEqual((out[0]["routed_ub_better"],out[0]["routed_ub_worse"]),(1,0))
        with self.assertRaisesRegex(ValueError,"group coverage"):
            list(compare(lf,ub,high,list("aabc"),2,1,2))

    def test_tied_branches(self):
        a = np.full((12,6),.25)
        result = next(compare(a,a,np.ones(12,dtype=bool),list(range(12)),20,31,20))
        self.assertEqual(result["fixed_arm"],"tie")
        self.assertEqual((result["random_lo"],result["random_hi"],result["room_hi"]),(0,0,0))
        self.assertIsNone(result["low_adv"])
