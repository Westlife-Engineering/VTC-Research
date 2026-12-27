import os
import unittest
import numpy as np
from common import save
from traceqa.panel import WORDS, geometry, delta
from traceqa.route import BUDGET, assess, rotate, projected, review, parse, tip_error


class TraceQA(unittest.TestCase):
    def test_values_and_positions(self):
        import torch
        from traceqa.read import render
        v = torch.arange(1,197,dtype=torch.half)[:,None]
        m,ix = render(v,"mean")
        u,y = render(v,"anchor")
        self.assertTrue(torch.equal(u,v[ix]) and torch.equal(y,ix))
        self.assertEqual(m[0].item(),8.5)
        self.assertAlmostEqual(render(v,"energy")[0][0].item(),(486/4)**.5,places=2)
        rep,ri = render(v,"repeat")
        tied,ti = render(v,"tied")
        rast,ki = render(v,"raster")
        self.assertTrue(torch.equal(tied,rast) and not torch.equal(ti,ki))
        self.assertEqual(ri[:4].tolist(),[0]*4)
        self.assertEqual(ti[:4].tolist(),[0,0,2,2])
        self.assertTrue(torch.equal(rep.sort(0).values,tied.sort(0).values))

    def test_clockwise(self):
        x = np.array([[90,100],[210,100]])
        self.assertEqual(rotate(x).tolist(),[[291,90],[291,210]])
        for k in range(4):
            z = geometry(x)
            self.assertEqual(z["word"],WORDS[(2*k)%4])
            x = rotate(x)
        self.assertEqual(delta(1,179),2)
        self.assertEqual(geometry(np.array([[12,4],[60,52]]))["word"],"falling")
        self.assertEqual(geometry(np.array([[4,52],[52,4]]))["word"],"rising")

    def test_score(self):
        z = np.array([[19,47],[190,47]])
        pixels = projected(np.array([[i,47] for i in range(19,191)]))
        r = assess(z,pixels,"horizontal",dict(raw='["horizontal",[190,47],[19,47]]',stop="eos"))
        self.assertTrue(r["joint"] and r["tips"] and r["consistent"])
        self.assertEqual(r["path"],1)
        self.assertLess(r["turn"],r["disk"])
        self.assertLess(r["disk"],r["path"])
        self.assertEqual(tip_error(z,z[::-1]),0)

    def test_match_swap(self):
        from traceqa.compare import swaps
        line = [[1,1],[101,1]]
        yes = dict(valid=True,predicted=line)
        no = dict(valid=False,predicted=None)
        truth = [(None,None,None,projected(np.array(line)))]*3
        result = swaps({"full":[yes,no,yes],"mean":[no,yes,yes]},truth)
        self.assertEqual([r["n"] for r in result],[1]*4)
        self.assertEqual([r["path"] for r in result],[1.]*4)

    def test_valid(self):
        def check(s):
            return parse(dict(raw=s,stop="eos"))
        for bad in ("[0,0],[0,0]","[392,3],[0,0]","[true,3],[0,0]","[0,0,30,40],[12,2]"):
            self.assertEqual(check('["rising",'+bad+']'),("rising",None))
        good = '```json\n["vertical",[10,0],[10,391]]\n```'
        self.assertIsNotNone(check(good)[1])
        self.assertEqual(parse(dict(raw=good,stop="cap")),(None,None))

    def test_area(self):
        for z in ([[0,0],[0,0]],[[0,0],[391,391]],[[357,-101],[357,410]]):
            self.assertEqual(review(z).sum(),BUDGET)
            self.assertTrue(np.array_equal(review(z),review(z[::-1])))

if __name__=="__main__":
    result = unittest.main(exit=False).result
    assert result.wasSuccessful()
    if "IED_OUT" in os.environ:
        save("summary.json",dict(tests=result.testsRun))
