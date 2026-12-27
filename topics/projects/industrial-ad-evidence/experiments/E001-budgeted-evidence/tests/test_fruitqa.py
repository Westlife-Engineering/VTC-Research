"""Check inventory logic, order inversion, duplicated inputs and the matched-total randomization."""
import itertools,unittest
import numpy as np
import torch

from fruitqa.design import DECISIONS,KEYS,qa,parse,targets
from fruitqa.mass import formats
from fruitqa.record_score import plan,decide,compute
from fruitqa.score import label_orders,permutation
from fruitqa.truth_table import target


class Fruit(unittest.TestCase):
    def test_gold_reversal(self):
        self.assertEqual(list(qa()),list(KEYS))
        for a in range(10):
            for b in range(10-a):
                obs = targets(a,b)
                for k,s in obs.items():
                    self.assertEqual(parse(k," "+s+". "),s)
                for k in DECISIONS:
                    self.assertEqual(target(k,a,b),obs[k]=="Yes")
                    self.assertEqual(compute((a,b))[k],obs[k])
                for r in ("record","reverse","separate"):
                    self.assertEqual(plan(r,obs,None,None),((a,b),0))
        self.assertEqual(parse("total","two"),"")
        self.assertEqual(parse("both","01"),"")
        self.assertEqual(parse("three","Yes..."),"")

    def test_feasible_sum(self):
        x = [10.,9.]+[0.]*8
        y = [0.,10.]+[0.]*8
        z = [0.,1.,9.]+[0.]*7
        self.assertEqual(decide(x,y,z),((1,1),0))
        self.assertEqual(decide(*([[0.]*10]*3)),((0,0),1))
        for a,b,c in np.random.default_rng(1204).normal(size=(10,3,10)):
            pair = max(((i,j) for i in range(10) for j in range(10) if i+j<10),key=lambda k:a[k[0]]+b[k[1]]+c[sum(k)])
            self.assertEqual(decide(a,b,c),(pair,0))

    def test_permutation(self):
        labels = (1,1,0,0)
        p = label_orders(labels)
        self.assertEqual(set(map(tuple,p)),set(itertools.permutations(labels)))
        self.assertEqual(len(p),6)
        self.assertEqual(label_orders((0,0,0,2,2,2,3,3,3)).shape,(1680,9))
        s = np.eye(2)[list(labels)]
        t,space,d = permutation(s,np.asarray(labels))
        self.assertEqual(t,1.)
        self.assertEqual(int((space>=t).sum()),1)
        self.assertAlmostEqual(space.mean(),0.)
        np.testing.assert_array_equal(d,np.ones(4))
        for row in (np.ones_like(s),np.tile([2,0],(4,1))):
            self.assertEqual(permutation(row,np.asarray(labels))[0],0.)

    def test_same_set_of_means(self):
        v = torch.randn(196,5,generator=torch.Generator().manual_seed(219)).half()
        a = {k:(x,ix) for k,x,ix in formats(v)}
        for key in ("corner","both","post","visual"):
            self.assertTrue(torch.equal(a["mean"][0],a[key][0]))
        self.assertTrue(torch.equal(a["corner"][1],a["mean"][1]+15))
        self.assertTrue(torch.equal(a["reorder"][0],a["raster"][0]))
        for key in ("repeat","reorder"):
            ix = a[key][1]
            for i,pos in enumerate(a["mean"][1]):
                self.assertTrue(torch.equal(a[key][0][ix==pos],a["mean"][0][i].expand(4,-1)))


if __name__=="__main__":
    unittest.main()
