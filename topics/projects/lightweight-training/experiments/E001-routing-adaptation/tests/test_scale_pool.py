"""Fixed group means for the Z1/Z2 map readout."""
import unittest
import torch

from lt.learn import inputs
from lt.routes import Routes


class FixedPool(unittest.TestCase):
    def test_group_readout(self):
        for key, plan, side in (("resolution", "LH", 24), ("tile_views", "TW", 16)):
            with self.subTest(plan=plan):
                n=side**2
                q={"hw":(side,side),"z":torch.arange(n).float().reshape(n,1)}
                r=Routes(q,[q])
                r.wide=[i/(n+1) for i in range(n)]
                c={"action":"eval","k":64,"ref_k":[16],key:plan}
                orig=inputs(r,"pool",64,c)
                ref,query=inputs(r,"pool",64,{**c,"feature":"map"})
                self.assertNotIn("extra",ref)
                self.assertTrue(torch.equal(ref["z"],orig[0]["z"]))
                self.assertTrue(torch.equal(query["z"],orig[1]["z"]))
                self.assertEqual(query["meta"]["aggregation"],"wide_mean")
                self.assertEqual(sorted(i for g in query["sources"] for i in g),list(range(n)))
                self.assertTrue(all(len(g)==n//64 for g in query["sources"]))
                torch.testing.assert_close(query["extra"][:,0],query["z"][:,0]/(n+1))
                self.assertEqual(query["extra"][:,0].tolist(),query["meta"]["selected_wide"])
                self.assertTrue(torch.equal(query["idx"],orig[1]["idx"]))
                with self.assertRaises(AssertionError):
                    inputs(r,"pool",64,{"action":"eval","k":64,"ref_k":[16],"feature":"map"})


if __name__=="__main__":
    unittest.main()
