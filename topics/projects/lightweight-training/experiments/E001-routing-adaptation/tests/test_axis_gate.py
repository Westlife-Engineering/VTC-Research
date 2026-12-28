"""Synthetic controls for visible DScale7c, independent of the stored runs."""
from itertools import permutations
import unittest

import numpy as np

from lt import axis_gate as g

IDS = ("upper-left","upper-right","lower-left","lower-right",g.NONE)


def sample(order=IDS, mass=(4,1,3,2,10), truth=IDS[0]):
    ids = list(order)
    y = ids.index(truth)
    q = dict(letters=list("ABCDE"),option_ids=dict(zip("ABCDE",ids)),target=y)
    p = dict(option_order=ids,target=y,pred=q["letters"][ids.index(g.NONE)],
             logits=np.log([mass[IDS.index(k)] for k in ids]))
    return q,p,truth


class TestAxisGate(unittest.TestCase):
    def test_permutations_and_halves(self):
        for order in permutations(IDS):
            x = g.location(*sample(order))
            for k,v in dict(gate=.5,quad=.4,lr=.7,ud=.5).items():
                self.assertAlmostEqual(x[k+"_ce"],-np.log(v))
            self.assertTrue(x["null_answer"] and x["lr_strict"])
            self.assertAlmostEqual(x["null_prob"],.5)
        for truth in IDS[:4]:
            x = g.location(*sample(truth=truth, mass=(1,3,2,4,1)))
            self.assertEqual(x["lr_strict"],truth.endswith("right"))
            self.assertEqual(x["ud_strict"],truth.startswith("lower"))
            self.assertEqual(x["both_strict"],truth == "lower-right")

    def test_tie_and_extreme_null(self):
        q,p,truth = sample(mass=(1,1,1,1,1))
        p["logits"][-1] = 1000
        x = g.location(q,p,truth)
        self.assertAlmostEqual(x["gate_ce"]+x["quad_ce"],1000)
        self.assertAlmostEqual(x["quad_ce"],np.log(4))
        self.assertFalse(x["lr_strict"] or x["ud_strict"] or x["both_strict"])

    def test_menu_drift(self):
        q,p,truth = sample()
        with self.assertRaises(ValueError):
            g.location(q,dict(p,option_order=p["option_order"][::-1]),truth)
        with self.assertRaises(ValueError):
            g.location(q,p,"lower-left")
        with self.assertRaises(ValueError):
            g.location(q,dict(p,target=1),truth)
        with self.assertRaises(ValueError):
            g.location(*sample(truth=g.NONE))

    def test_answer_changes_and_step_pairing(self):
        x = dict(loc_hit=np.array([1.,0.,0.]),null_answer=np.array([0.,1.,0.]),invalid=np.zeros(3))
        y = dict(x, loc_hit=x["null_answer"],null_answer=x["loc_hit"])
        rows = list(g.transitions("m512",576,x,y))
        self.assertEqual({(r["reword"],r["factored"]) for r in rows if r["count"]},
                         {("hit","null"),("null","hit"),("wrong","wrong")})
        w = g.fc.product_matrix(["a","a","b"])
        for row in g.changes("m512",x,x,w):
            self.assertEqual((row["change"],row["lo"],row["hi"]),(0.,0.,0.))

    def test_product_pairing_and_replay(self):
        w = g.fc.product_matrix(["a","a","b"])
        x,y = np.array([1.,0.,0.]),np.array([0.,1.,1.])
        row, = g.paired("m512",576,dict(loc_hit=x),dict(loc_hit=y),w)
        self.assertEqual((row["up"],row["down"],row["lo"],row["hi"]),(2,1,0.,1.))
        ref = dict(row,policy="576",contrast="factored_minus_reword",subset="visible",
                   before=1/3,after=2/3)
        g.verify(row,[ref])
        with self.assertRaises(ValueError):
            g.verify(row,[dict(ref,lo=-1)])
