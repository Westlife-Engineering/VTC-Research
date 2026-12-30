"""B6 synthetic tests. CPU only, no datasets, model or run directory."""
import copy
import unittest
from unittest.mock import patch

import torch

from e002 import inc_reflect as worker, inc_reflect_check as check, inc_counterpart as j4


class ReflectTests(unittest.TestCase):
    @staticmethod
    def sample():
        rng = torch.Generator().manual_seed(9218)
        r,q = torch.randn(2,576,128,generator=rng).bfloat16()
        ids = torch.tensor(sorted([24*i+j for i in range(3) for j in range(3)]+list(range(72,87))))
        return r,q,ids

    def test_opposites_and_norms(self):
        x = torch.tensor([[2.,0.,0.]])
        y = torch.tensor([[3.,4.,0.]])
        z = worker.directions(x,y,torch.tensor([[1.,0.,5.]]))
        self.assertEqual(tuple(z),check.ARMS)
        for arm,expected in dict(base=[2,0,0],self=[3,4,0],reflect=[3,-4,0],rotated=[3,0,4],
                                 reflect_rot=[3,0,-4],scale=[5,0,0],unit_self=[1.2,1.6,0],
                                 unit_reflect=[1.2,-1.6,0]).items():
            torch.testing.assert_close(z[arm],torch.tensor([expected],dtype=torch.float32))
        with self.assertRaises(ValueError):
            worker.directions(x,y,x)

    def test_j4_alignment(self):
        r,q,s = self.sample()
        r0,q0 = r.clone(),q.clone()
        rows,anchors,proof = worker.interventions(r,q,s)
        old,idx,prior = j4.interventions(r,q,s)
        self.assertTrue(torch.equal(anchors,idx))
        self.assertEqual(proof["perm"],prior["perm"])
        for arm in ("base","self","rotated"):
            self.assertTrue(torch.equal(rows[arm],old[arm]))
        outside = sorted(set(range(64))-set(proof["changed"]))
        for arm,z in rows.items():
            self.assertTrue(torch.equal(z[outside],old["base"][outside]))
        self.assertTrue(torch.equal(r,r0) and torch.equal(q,q0))

    def test_dose_reconstruction(self):
        r,q,s = self.sample()
        rows,_,proof = worker.interventions(r,q,s)
        table = check.geometry(proof,s.tolist())
        self.assertEqual(len(table),len(proof["changed"])*8)
        for z in table:
            name,index = z["arm"],z["pool"]
            a,b = rows["base"][index].double(),rows[name][index].double()
            self.assertAlmostEqual(z["l2"],float((a-b).norm()))
            self.assertAlmostEqual(z["norm"],float(b.norm()))
            self.assertLess(z["bf16_rel"],.004)
            self.assertLess(abs(z["angle_error"]),.004)
            self.assertEqual(z["moved"],int(not torch.equal(a,b)))

    def test_reject_wrong_mirror_or_wrong_pool(self):
        r,q,s = self.sample()
        proof = worker.interventions(r,q,s)[2]
        bad = copy.deepcopy(proof)
        bad["moved"]["scale"].append(63)
        with self.assertRaises(ValueError):
            check.geometry(bad,s.tolist())
        bad = copy.deepcopy(proof)
        g = torch.tensor(bad["gram"][0],dtype=torch.double)
        perm = [0,1,4,3,2,5,6,7,8]
        bad["gram"][0] = g[perm][:,perm].tolist()
        with self.assertRaises(ValueError):
            check.geometry(bad,s.tolist())

    def test_summary_unique(self):
        names = [m+"."+a for m in ("ad","qwen") for a in check.ARMS]
        fake = dict.fromkeys(names)
        def metrics(name,*args):
            row = dict(arm=name,pair_id="same")
            return dict(arm=name),{"same":row},[dict(arm=name)]
        with patch.object(check.score,"metrics",metrics),patch.object(check.score,"compare",return_value=[{}]):
            tables = check.summarize(fake,{}, {}, {})
        self.assertEqual([r["arm"] for r in tables["cases"]],names)
        self.assertEqual(len(tables["flips"]),8*7*2)
        for row in tables["flips"]:
            self.assertEqual(row["reference"].split(".")[0],row["model"])


if __name__=="__main__":
    unittest.main()
