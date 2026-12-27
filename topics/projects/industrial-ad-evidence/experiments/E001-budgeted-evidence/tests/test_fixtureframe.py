import unittest
import numpy as np

from fixtureframe.panel import HALF, answer, ask, options, suite
from fixtureframe.score import cascade, change, grouped, parse


class FixtureFrame(unittest.TestCase):
    def test_clockwise(self):
        # Image right becomes fixture right/top/left/bottom.
        for d,expected in [(1,[1,0,3,2]),(0,[0,3,2,1])]:
            a = "x" if d==1 else "y"
            for r,e in enumerate(expected):
                for o in range(2):
                    j = answer(d,a,r,o)
                    self.assertEqual(options(a,r,o)[j],e)
                    self.assertEqual(answer(d,a,(r+2)%4,o),1-j)
                    self.assertEqual(answer((d+2)%4,a,r,o),1-j)
                    self.assertEqual(answer(d,a,r,1-o),1-j)
        self.assertIn("A. fixture top (image right)",ask("x","mapped",1,0))
        self.assertIn("A. fixture top (image left)",ask("x","mapped",3,0))
        self.assertEqual(sum(len(q) for q in suite().values()),100)

    def test_exact(self):
        for raw,value in [("A",0),("B.",1),("A A",-1),("a",-1),("A..",-1),("A or B",-1)]:
            z = dict(raw=raw,stop="eos")
            self.assertEqual(parse(z,False),value)
            self.assertEqual(parse(z,True),value if len(raw)==1 else -1)
            self.assertEqual(parse(dict(z,stop="cap"),False),-1)

    def test_groups(self):
        x = np.ones((2,4,2),bool)
        x[0,2,1] = False
        x[1,1,0] = False
        self.assertEqual(grouped(x).tolist(),[[False,True],[True,False]])
        self.assertEqual(change(grouped(x),~grouped(x)),dict(n=4,full=2,mean=2,lost=2,gained=2))

    def test_predicted_side_only(self):
        table = {"x"+str(d):{k:dict(raw="AB"[d==1],stop="eos") for k in suite()["x1"]} for d in HALF["x"]}
        out = cascade([dict(axis="x"),dict(axis="x")],np.array([[[1,0]],[[0,-1]]]),table,"mapped",False)
        self.assertEqual(out[0].tolist(),[[1,1]]*4)
        self.assertEqual(out[1].tolist(),[[0,-1]]*4)

class FixtureCross(unittest.TestCase):
    def test_fixed_offsets_cancel_without_fabricating_a_correct_answer(self):
        from fixtureframe.cross import interaction
        i,r,o = np.indices((2,4,2))
        y = i^(r//2)^o
        sign = 1-2*y
        scores = 30+i*2+r+o
        pairs = np.array([[0,1]])
        for bonus in (0,1,4):
            margin = (scores+bonus*sign)*sign
            d,both,four = interaction(np.zeros_like(y),y,margin,pairs)
            self.assertTrue((d==4*bonus).all())
            self.assertTrue((both==(bonus>1)).all())
            self.assertFalse(four.any())
        self.assertTrue(interaction(y,y,np.ones_like(y),pairs)[2].all())
        with self.assertRaises(AssertionError):
            interaction(y,y,np.ones_like(y),np.array([[0,0]]))

    def test_swaps(self):
        from fixtureframe.cross import axes
        i,r,o = np.indices((2,4,2))
        y = i^(r//2)^o
        pairs = np.array([[0,1]])
        q = list(axes(y,y,pairs))
        self.assertTrue(all(s["right"]==s["flipped"]==s["n"]==8 for s in q))
        ignore_rotation = np.broadcast_to(i^o,y.shape)
        a,b,c = axes(ignore_rotation,y,pairs)
        self.assertEqual((a["flipped"],b["flipped"],c["flipped"]),(0,8,8))
