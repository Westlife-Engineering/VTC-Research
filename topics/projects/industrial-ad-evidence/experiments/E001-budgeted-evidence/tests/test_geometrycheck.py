import unittest
from geometrycheck.rules import coords,evaluate,displacement,describe


def boxes(*r):
    state,rects=coords(dict(width=100,height=100,gt_boxes=list(r)))
    assert state=="ok"
    return rects


class TestGeometry(unittest.TestCase):
    def test_invalid(self):
        self.assertEqual(coords(dict(width=50,height=70,gt_boxes=[[1,1,51,10]]))[0],"invalid")
        self.assertEqual(coords(None)[0],"missing")

    def test_roles(self):
        self.assertEqual(describe("Top right."),("frame",(1,-1)))
        self.assertEqual(describe("Bottom center."),("frame",(0,1)))
        self.assertEqual(describe("On the left side"),("frame",(-1,None)))
        self.assertEqual(describe("Top right lead.")[0],"layout")
        self.assertEqual(describe("On the top of the PCB")[0],"part")
        self.assertEqual(describe("On the cap")[0],"unmapped")

    def test_half_boundaries(self):
        a=boxes((39,0,51,20))
        self.assertEqual(evaluate(a,(-1,-1))["state"],"support")
        self.assertFalse(evaluate(a,(-1,-1))["edge"])
        self.assertEqual(evaluate(a,(1,-1))["state"],"opposed")
        self.assertEqual(evaluate(boxes((40,0,52,20)),(-1,-1))["state"],"unclear")

    def test_no_vote(self):
        a=boxes((0,0,20,20),(80,0,100,20))
        self.assertEqual(evaluate(a,(-1,-1))["state"],"unclear")
        self.assertEqual(evaluate(a,(0,-1))["state"],"unclear")
        self.assertEqual(evaluate(a,(1,1))["state"],"opposed")

    def test_displacement(self):
        x=boxes((5,5,15,15))
        y=boxes((15,15,25,25))
        z=boxes((5,5,15,15),(15,15,25,25))
        self.assertEqual(displacement(x,y,(-1,-1),(1,1))["outcome"],"forward")
        self.assertEqual(displacement(y,x,(-1,-1),(1,1))["outcome"],"reverse")
        self.assertEqual(displacement(x,z,(-1,-1),(1,1))["outcome"],"unclear")
        self.assertEqual(displacement(x,z,(-1,None),(None,1))["outcome"],"unavailable")
