"""D81. End-to-end paired donors, sentinels and independent original evidence on synthetic rows."""
import unittest
import numpy as np
import torch

from test_direction_bank import synthetic
import tie_mechanism as tm
import tie_bank


class TestMechanism(unittest.TestCase):
    def exercise(self,x):
        ids=list("abcdef")
        g=tm.db.Geometry(x,16)
        budget=48
        prior,_,_=tie_bank.experiment(g,ids,budget,lambda:None)
        votes=np.bincount(g.lists[:,:10].ravel(),minlength=96)
        before=dict(methods=prior,votes_sha=tm.db._sha(votes))
        methods,items,strata,pairs=tm.experiment(g,ids,before,budget,4,lambda:None)
        self.assertEqual(len(items),8)
        self.assertEqual(len(strata),8*16)
        self.assertEqual(len(pairs),4*16)
        detail={(x["method"],x["subset"]):x for x in strata}
        for x in items:
            self.assertEqual(x["hits"],items[0]["hits"])
            self.assertEqual(x["other_prefix"]+10*x["all_ten"],x["rank_same"])
            for k in ["cells","delta","error","hits"]:
                self.assertAlmostEqual(x[k],sum(detail[x["method"],f"row_{j:02d}"][k] for j in range(4)))
        reduced={d["method"]:d["error"] for d in items}
        for x in pairs:
            if x["subset"]!="all":continue
            self.assertAlmostEqual(x["gain"],(reduced["origin"]+reduced["reverse"]-
                                            reduced[x["first"]]-reduced[x["second"]])/2)
        self.assertEqual(detail["reverse","identical"]["changed"],0)
        self.assertEqual(detail["reverse","substituted"]["cells"],detail["reverse","substituted"]["changed"])
        for name in tm.METHODS[:2]:
            self.assertEqual(methods[name]["neighbors_sha"],prior[name]["neighbors_sha"])
        before["methods"]["origin"]["neighbors_sha"]="drift"
        with self.assertRaises(AssertionError):
            tm.experiment(g,ids,before,budget,4,lambda:None)
        return items

    def test_mixed(self):
        data=self.exercise(synthetic(6,16,7))
        self.assertGreater(data[1]["changed"],0)
        self.assertEqual(data[1]["valid"],96)

    def test_fallback(self):
        data=self.exercise(torch.tensor([[1.,0.]]).repeat(96,1))
        self.assertTrue(all(x["error"]==x["valid"]==0 for x in data))


if __name__=="__main__":unittest.main()
