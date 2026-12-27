import json
import unittest

from pointqa.boxrules import parse_box
from referral.panel import questions,MODES,SIDE
from referral.score import bits,evaluate_one,place


class ReferentialTests(unittest.TestCase):
    def answer(self,coords):
        return dict(raw=json.dumps([dict(label="defect",bbox_2d=coords)]),stop="eos",tokens=[1])

    def test_remap_and_gutter(self):
        truth=[place([[0,0,1,1]],i) for i in (0,1)]
        self.assertEqual(truth,[[(0.,.25,.5,.75)],[(.5,.25,1.,.75)]])
        box=self.answer([336,168,672,504])
        self.assertEqual(parse_box(box["raw"],"eos")[0],"range")
        a=evaluate_one(box,truth,1)
        self.assertEqual((a["panel"],a["iou"],a["hit"],a["wrong"]),(1,1.,1,0))
        self.assertEqual(evaluate_one(box,truth,0)["wrong"],1)
        x=evaluate_one(self.answer([0,0,100,120]),truth,0)
        self.assertEqual((x["side"],x["panel"],x["hit"]),(1,0,0))
        c=evaluate_one(self.answer([166,167,506,169]),truth,1)
        self.assertEqual((c["side"],c["panel"],c["hit"]),(1,1,1))
        s=evaluate_one(self.answer([0,168,SIDE,504,"defect"]),truth,0)
        self.assertEqual((s["reason"],s["valid"],s["panel"]),("syntax",0,0))

    def test_questions(self):
        d={"category":"cable","items":[dict(notes={k:"thin" for k in MODES if k!="side"}) for i in (0,1)]}
        f,r=(questions(d,b) for b in (0,1))
        self.assertEqual(len(set(f.values())),3)
        self.assertEqual(f["own.F1"],r["peer.M0"])
        self.assertEqual(f["side0"],r["side1"])
        self.assertNotEqual(f["side0"],r["side0"])

    def test_joint(self):
        m=[[dict(hit=i) for i in row] for row in ((1,0),(1,0))]
        self.assertEqual(bits(m,"hit","reply").sum(),2)
        self.assertEqual(bits(m,"hit","layout").sum(),0)
        self.assertEqual(bits(m,"hit","target").sum(),1)
        self.assertEqual(bits(m,"hit","scene").sum(),0)

    def test_assignment(self):
        from referral.match import assignment
        from referral.panel import joint
        # Both notes favour the left side in isolation. The second has the stronger claim.
        self.assertEqual(assignment((4.,2.),(10.,7.)),(1,0))
        self.assertEqual(assignment((14.,12.),(-4.,-7.)),(1,0))
        self.assertEqual(assignment((2.,4.),(7.,10.)),(0,1))
        self.assertEqual(assignment((4.,2.),(7.,5.)),(-1,-1))
        d={"category":"grid","items":[dict(notes={k:t for k in MODES if k!="side"}) for t in ("dark","thin")]}
        self.assertEqual(joint(d,0),joint(d,1))
        self.assertNotEqual(joint(d,0)["name0"],joint(d,0)["name1"])

    def test_chosen_tile(self):
        from referral.detail import read_box
        truth=[place([[0,0,1,1]],i) for i in (0,1)]
        x=self.answer([0,0,336,336])
        y=self.answer([0,0,72,84])
        z={"arms":{"local":{"answers":[x,y]},"global":{"answers":[x,y]}}}
        self.assertEqual(read_box(None,z,1,"local",1),(x,1))
        self.assertEqual(read_box(None,z,0,"global",1),(y,None))
        self.assertEqual(evaluate_one(x,truth,0,1)["wrong"],1)
        self.assertEqual(evaluate_one(x,truth,1,1)["iou"],1)
        blank,t=read_box(None,z,0,"local",-1)
        self.assertEqual(evaluate_one(blank,truth,0,t)["valid"],0)
