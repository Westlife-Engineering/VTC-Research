"""RG. Independent order, decision, null and grouping checks."""
from itertools import permutations, product
import unittest

import numpy as np

from askfield.design import draft, letter, prompt
from askfield.score import interval, matched, parse, result


class TestAskField(unittest.TestCase):
    def test_prompt_swaps_independent(self):
        for j,k in product(range(2),repeat=2):
            s = prompt("bottle",(0,1),j,k)
            self.assertEqual(s.index("small break") > s.index("right half"), bool(j))
            self.assertIn(("A. The defect type.","A. The location.")[k], s)
            self.assertNotIn("contamination",s)
            self.assertNotIn("left half",s)

    def test_letter(self):
        a = dict(raw=" B. ",stop="eos",tokens=[1,2],scores=[0,1])
        for k in range(2):
            self.assertEqual(parse(a,k,[0,1]),1-k)
        for s in ("B..","B .","A or B","Type","C.","a",""):
            self.assertEqual(letter(dict(a,raw=s)),-1)
        self.assertEqual(parse(dict(a,stop="cap"),1,[0,1]),-1)

    def test_confidence(self):
        b = dict(raw="B",stop="eos",tokens=[1],scores=np.log([.1,.4,.05,.05]),mass=.6)
        d = draft({"kind1":b,"where1":b},1,[0,1])
        self.assertEqual(d["picks"],[0,0])
        np.testing.assert_allclose(d["confidence"],[.4,.4])

    def test_one_replacement(self):
        for x,y,u,v,field in product(range(2),range(2),range(2),range(2),(-1,0,1)):
            final = [x,y]
            if field >= 0:
                final[field] = (u,v)[field]
            self.assertEqual(result(x==u,y==v,field),final==[u,v])

    def test_matched_preserves_whole_orders(self):
        g = np.random.default_rng(15)
        k,h = g.integers(2,size=(2,2,3,2,2,2)).astype(bool)
        a = g.integers(-1,2,size=k.shape)
        want = np.mean([result(k,h,a[:,p]) for p in permutations(range(3))],axis=0)
        np.testing.assert_allclose(matched(k,h,a),want)

    def test_grouped(self):
        # Opposite effects on two orders of every image cancel exactly under every draw.
        d = np.ones((6,12,2,2,2))
        d[:,:,1] *= -1
        draws = np.random.default_rng(0).integers(3,size=(512,24,3))
        self.assertEqual(interval(d,draws),[0,0])


if __name__=="__main__":
    unittest.main()
