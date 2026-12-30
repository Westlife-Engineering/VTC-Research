"""J4 synthetic CPU controls. No models, files, images or GPU required."""
import copy
import itertools
import unittest

import torch

from e002 import inc_counterpart as w, inc_counterpart_check as c
from e002.questions import DEFECT_LABELS,NONE


class CounterpartTests(unittest.TestCase):
    @staticmethod
    def rows():
        g = torch.Generator().manual_seed(43)
        r,t = torch.randn(2,576,96,generator=g).bfloat16()
        cells = torch.tensor(sorted([24*i+j for i in range(3) for j in range(3)]+list(range(72,87))))
        return r,t,cells

    def test_cross_optimal(self):
        pools = [0,0,1,1,2,3]
        d = torch.rand(6,6,generator=torch.Generator().manual_seed(31)).tolist()
        p,u,v = w.assignment(d,pools)
        def cost(a):
            return sum(abs(d[i][i]-d[i][j]) for i,j in enumerate(a))
        best = min(cost(a) for a in itertools.permutations(range(6))
                   if all(pools[i]!=pools[j] for i,j in enumerate(a)))
        self.assertAlmostEqual(cost(p),best)
        self.assertAlmostEqual(sum(u)+sum(v),best)
        with self.assertRaises(ValueError):
            w.assignment(d,[0,0,0,0,1,1])

    def test_inputs_and_geometry(self):
        r,t,s = self.rows()
        saved = r.clone(),t.clone()
        rows,anchors,proof = w.interventions(r,t,s)
        self.assertTrue(torch.equal(saved[0],r) and torch.equal(saved[1],t))
        self.assertEqual(anchors.tolist(),[i*72+j*3 for i in range(8) for j in range(8)])
        for arm,cells in (("base",None),("self",s),("cross",s[proof["perm"]])):
            z = r.clone()
            if cells is not None:
                z[s] = t[cells]
            pools = z.float().view(8,3,8,3,-1).mean((1,3)).reshape(64,-1)
            self.assertTrue(torch.equal(pools.bfloat16(),rows[arm]))
        out = c.geometry(proof,s.tolist())
        self.assertEqual(len(out),len(proof["changed"])*4)
        for item in out:
            arm,pool = item["arm"],item["pool"]
            self.assertAlmostEqual(item["l2"],float((rows[arm][pool].double()-rows["base"][pool].double()).norm()))
            if arm in ("normal","rotated"):
                self.assertLess(abs(item["angle_diff"]),.01)
                self.assertLess(abs(item["norm_diff"])/item["norm"],.01)

    def test_tamper(self):
        r,t,s = self.rows()
        proof = w.interventions(r,t,s)[2]
        for name in ("perm","pools","u","changed","gram"):
            bad = copy.deepcopy(proof)
            if name=="gram":
                bad[name][0][3][3] += 1.
            else:
                bad[name][0] += 1
            with self.assertRaises(ValueError):
                c.geometry(bad,s.tolist())
        with self.assertRaises(ValueError):
            w.interventions(r,r,s)

    def test_positions(self):
        anchors = [72*i+j*3 for i in range(8) for j in range(8)]
        for ad,width in ((True,100),(False,24)):
            pos = c.positions(anchors,list(range(24)),60,ad)
            self.assertEqual(pos.shape,(3,1,148))
            self.assertEqual(pos[:,0,81].tolist(),[17+width]*3)
            self.assertEqual(pos[:,0,-1].tolist(),[59+2*width]*3)

    def test_semantics_and_pairs(self):
        menu = dict(zip("ABCDEFGHI",[*DEFECT_LABELS,NONE]))
        z = dict(menu=menu,scores={k:-4. for k in menu},pred="I",correct=True,
                 invalid=False,tie=False,changed_tie=False,library=40)
        z["scores"].update(I=-.2,F=-2.)
        one = c.semantic(z,"QS")
        self.assertEqual((one["actual"],one["forced"],one["rank1"]),(NONE,"QS",1))
        z["scores"]["I"] = -6.
        two = c.semantic(z,"QS")
        self.assertLess(one["gate"],two["gate"])
        self.assertEqual(one["E"],two["E"])
        self.assertAlmostEqual(one["QS_HS"],2.)
        z["scores"]["D"] = -1.
        three = c.semantic(z,"QS")
        a = {("ad","x",s,arm):dict(one if s=="N" or arm=="base" else three)
             for s in ("N","V") for arm in ("base","self")}
        c.paired(a)
        v = a["ad","x","V","self"]
        self.assertEqual(v["rank1_loss"],1)
        self.assertAlmostEqual(v["D_QS"],-v["base_minus_QS"])
        self.assertLess(v["D_QS"],0.)


if __name__=="__main__":
    unittest.main()
