import unittest
from types import SimpleNamespace

import numpy as np

from ivt.discrimination import draw_auc, group_weights, indicators, subset, STEM


class BinaryRanking(unittest.TestCase):
    def test_two_options_follow_menu_and_gold(self):
        images = [dict(id=str(i),status="abnormal" if i else "normal") for i in range(3)]
        for image in images:
            image.update(source="a",category="b")
        qs = [dict(options=opts,prompt=STEM) for opts in
              (["No.","Yes."],["Yes.","No."],["No.","Yes."])]
        meta = dict(slot=np.array([0,1,1]),questions=qs,owner=[0,1,2],y=[0,0,0])
        r = SimpleNamespace(meta=meta,images=images,margin=np.array([[2.],[3.],[-4.]]),
                            pred=np.array([[0],[0],[1]]))
        rows = subset(r)
        self.assertEqual([t[2] for t in rows],["B","A","B"])
        self.assertEqual([float(t[6][0]) for t in rows],[-2.,3.,4.])
        self.assertEqual([int(t[7][0]) for t in rows],[0,1,1])
        self.assertEqual(rows[2][3:5],(1,0))

    def test_ties_and_repeated_observations(self):
        a = np.array([[3.,0],[4.,1],[1.,0]])
        b = np.array([[3.,1],[2.,1.]])
        comp,tie = indicators(a,b)
        self.assertEqual(int(tie.sum()),3)
        left = np.array([[0,2,1],[3,0,0],[1,1,1]])
        right = np.array([[0,2],[2,0],[1,1]])
        actual = draw_auc(comp,left,right)
        for j,(l,r) in enumerate(zip(left,right)):
            x,y = np.repeat(a,l,axis=0),np.repeat(b,r,axis=0)
            for m in range(2):
                wins = [1. if p>n else (.5 if p==n else 0.) for p in y[:,m] for n in x[:,m]]
                self.assertAlmostEqual(actual[j,m],100*np.mean(wins))

    def test_equal_source_category_order(self):
        keys = [(s,c,l) for s,c in (("a","one"),("a","two"),("b","three")) for l in "AB"]
        weights=group_weights(keys)
        self.assertEqual([weights[k] for k in keys],[.125]*4+[.25]*2)
        with self.assertRaises(AssertionError):
            group_weights(keys[:-1])
