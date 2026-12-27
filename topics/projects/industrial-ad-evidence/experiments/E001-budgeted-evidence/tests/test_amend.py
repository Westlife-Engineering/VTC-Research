"""Independent checks of balanced reports, companion claims and semantic drift arithmetic."""
from itertools import product
import unittest

import numpy as np

from amend.anticipate_score import margins,effects,agree
from amend.design import desired,questions,parse,spec,index
from amend.inventory import side
from amend.panel import SETS
from amend.period import analyze,strip_dot
from amend.score import analyze as summarize,METHODS,EXTRA
from amend.verify import claims,key,fields
from amend.verify_score import unpack,edits
from amend.transfer import scale_free


def exact(k,t):
    z = desired(k,t)
    j = index(k,z)
    return dict(raw="ABCD"[j],scores=[int(i==j) for i in range(4)],tokens=[1],stop="eos")


class TestReports(unittest.TestCase):
    def test_bbox_exclusion(self):
        box = dict(gt_boxes=[[2,52,48,86]],width=100,height=100)
        self.assertEqual(side(box,"x")[0],-1)
        self.assertEqual(side(box,"y")[0],1)
        box["gt_boxes"][0][2] = 49
        self.assertEqual(side(box,"x")[0],0)

    def test_all_semantic_permutations(self):
        for c,t in product(SETS,range(4)):
            z = {k:exact(k,t) for k in questions(c)}
            self.assertEqual(len(z),14)
            for k,r in z.items():
                task,j,draft,n = spec(k)
                ans = parse(k,r)
                self.assertEqual(ans,desired(k,t))
                if draft is not None:
                    kind,pos = fields(t)
                    error = 2*int(draft//2!=kind)+int(draft%2!=pos)
                    self.assertEqual(error,ans)
                self.assertEqual(index(k,index(k,ans)),ans)
            flags,_,_,result = summarize(z,t)
            self.assertTrue(all(flags.values()))
            self.assertEqual(result["true_unique"],2)
            self.assertEqual(result["fields"],2)

    def test_period(self):
        self.assertEqual(strip_dot(" B. "),"B")
        for s in ("A..","A)","XA.","A B","E.","a."):
            self.assertEqual(strip_dot(s),s)
        self.assertEqual(parse("where0",dict(raw="C",stop="eos")),-1)
        self.assertEqual(parse("where1",dict(raw="A",stop="cap")),-1)

    def test_alias(self):
        shared = {k:{**exact(k,1),"raw":"A."} for k in questions("tile")}
        rows = [("tile",0,t,{a:{k:v.copy() for k,v in shared.items()} if a in METHODS else shared
                              for a in (*METHODS,*EXTRA)},1.) for t in range(4)]
        # Use one distinct answer dictionary per arm as in the recorded blind and gold controls.
        gold = {k:r.copy() for k,r in shared.items()}
        for row in rows:
            row[3]["gold"] = gold
        relaxed,stats = analyze("3B",rows)
        self.assertTrue(all(x["period"]==x["n"] and x["letter"]==0 for x in stats))
        self.assertEqual(shared["kind0"]["raw"],"A.")
        self.assertEqual(relaxed[3][3]["blind"]["where0"]["raw"],"A")

    def test_verification(self):
        for c in SETS:
            a,b = claims(c),claims(c,True)
            self.assertEqual(len(a),24)
            self.assertEqual(sum(a[k]==b[k] for k in a),8)
        all_ = []
        for truth in range(4):
            z = {}
            for f,p,v,b in product(range(2),range(2),range(2),(-1,0,1)):
                yes = (fields(truth)[f]==v)^bool(p)
                z[key(f,p,v,b)] = dict(raw="Yes." if yes else "No",scores=[int(yes),1-int(yes)],
                                        stop="eos",tokens=[1])
            y,d = unpack(z,truth)
            np.testing.assert_array_equal(y[:,:,0,:],np.zeros((2,2,3)))
            np.testing.assert_array_equal(y[:,:,1,:],np.ones((2,2,3)))
            np.testing.assert_array_equal(d,y*2-1)
            all_.append(y)
        actions = edits(np.stack(all_))
        self.assertTrue((actions==3).all())
        u = np.ones((4,2,2,2,3),dtype=int)
        np.testing.assert_array_equal(edits(u)[0,0,0],[0,1,2,3])
        u[0,0,0,0,0] = -1
        self.assertEqual(edits(u)[0,0,0,1],-1)

    def test_marginalization(self):
        z = {k:exact(k,2) for k in questions("carpet")}
        for tag,bit,value,side in (("kind",1,-1,1),("where",1,1,0),("joint",2,-.5,1),("joint",1,.5,0)):
            a,b = margins(z,tag,bit)
            np.testing.assert_array_equal(a,[value,value])
            np.testing.assert_array_equal(b,[side,side])
        np.testing.assert_array_equal(effects(np.array([[[1,3],[4,2]]])),[[1,2]])

    def test_prediction_no_mixed_units(self):
        x,y = np.array([1.,0.,2.,4.]),np.array([-1.,3.,0.,2.])
        m = agree(x,y)
        self.assertEqual((m["right"],m["wrong"],m["tie"],m["signed"]),(1,1,1,1))
        self.assertNotIn("mae",scale_free(y,x,False))


if __name__=="__main__":
    unittest.main()
