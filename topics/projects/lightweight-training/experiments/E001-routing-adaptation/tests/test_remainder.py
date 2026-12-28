import unittest
import torch

from lt.learn import inputs
from lt.routes import Routes, _top
from lt.routes_action import GROUPS
from lt.routes_remainder import NAMES


class Remainder(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(191)
        def sample():
            return dict(hw=(16,16),z=torch.randn(256,64).bfloat16(),h16=torch.randn(256,4,32).bfloat16())
        self.r=Routes(sample(),[sample()])

    def slot(self,name):
        return inputs(self.r,name,70,dict(feature="map",ref_k=[16]))[-1]

    def test_factorial_controls(self):
        for a in ("near","second"):
            base=self.slot("action_"+a)
            anc,val,peak,sparse=[self.slot(f"rest_{a}_{m}") for m in ("anchor","value","peak","sparse")]
            for x,y in ((base,val),(anc,peak)):
                self.assertTrue(torch.equal(x["idx"],y["idx"]))
                self.assertTrue(torch.equal(x["extra"],y["extra"]))
            for v in (anc,val,peak,sparse):
                self.assertEqual(base["meta"]["opened"],v["meta"]["opened"])
                self.assertEqual(v["meta"]["plan"],base["meta"]["plan"])
                self.assertEqual(v["idx"].tolist(),sorted(set(v["idx"].tolist())))
                for i in v["meta"]["protected"]:
                    pos=v["idx"].tolist().index(i)
                    self.assertEqual(v["sources"][pos],[i])
                    self.assertTrue(torch.equal(v["z"][pos],self.r.z[i]))
            for x,y in ((base,anc),(val,peak)):
                z=lambda t:{tuple(s):w for s,w in zip(t["sources"],t["z"])}
                self.assertEqual(z(x).keys(),z(y).keys())
                for s,w in z(x).items():
                    self.assertTrue(torch.equal(z(y)[s],w))
            self.assertEqual(peak["meta"]["peaks"],peak["idx"].tolist())
            self.assertTrue(torch.equal(peak["z"],self.r.z[peak["idx"]]))
            keep=set(sparse["meta"]["protected"])
            self.assertEqual(set(sparse["idx"].tolist()),keep|set([i for i in _top(self.r.wide,256) if i not in keep][:62]))
            self.assertGreaterEqual(sparse["meta"]["raw_common_wide"],62)

    def test_equal_scores_and_bounds(self):
        self.r.wide=[.4]*256
        for name in NAMES:
            x=self.slot(name)
            self.assertEqual(x["z"].shape,(70,64))
            self.assertEqual(len(x["meta"]["protected"]),8)
            self.assertTrue(torch.isfinite(x["extra"]).all())
        with self.assertRaises(ValueError):
            self.r.route(NAMES[0],64)
        with self.assertRaises(ValueError):
            self.r.route("rest_near_unknown",70)
        self.assertEqual(len(GROUPS),64)
