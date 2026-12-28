import unittest

import numpy as np
import torch
from lt import matched_train_audit as audit


class Matched(unittest.TestCase):
    def test_loss(self):
        for mode in audit.mo.MODES:
            for x,y in ((-2.,3.),(45.,-4.),(-.5,-.5)):
                t = audit.mo.terms(torch.tensor(x),torch.tensor(y),mode)
                self.assertAlmostEqual(audit.penalty(mode,x,y),float(t),places=5)
        self.assertLess(audit.penalty("difference",4,-2),audit.penalty("point",4,-2))
        self.assertLess(audit.penalty("point",4,-2),audit.penalty("weak",4,-2))

    def test_gap_not_both(self):
        x = np.asarray([[3,5],[1,-1],[2,2]])
        y = np.asarray([[-2,-1],[1,-1],[1,1]])
        a,b,p = audit.paired(x,y,np.ones((3,2,2),bool))
        self.assertEqual(p["direction"].tolist(),[1,.5,1])
        self.assertEqual(p["both_over_foil"].tolist(),[False,False,True])
        self.assertEqual(p["weakest"].tolist(),[-1.5,0,1])
        a,b,p = audit.paired(x[:1],y[:1],np.array([[[0,1],[0,0]]]))
        self.assertEqual((a.item(),b.item()),(3,-1))
        with self.assertRaises(ValueError):
            audit.paired(x,y,np.zeros((3,2,2),bool))

    def test_menus(self):
        def make(i,ids):
            return dict(visibility="visible",category="A",camera="C",support_view_ids=["fixed"],
                view_id=i,questions=dict(type=dict(semantic_answer="ab"[i],
                prompt=ids,option_ids=dict(zip("ABC",ids))),loc=dict(semantic_answer="upper-left")))
        r = [make(0,"abc"),make(1,"cba")]
        rev = {0:make(0,"bac"),1:make(1,"acb")}
        masks = list(audit.edges(r,rev,"type"))
        self.assertEqual([len(v[2]) for v in masks],[1,0,0,1])
        rev[1] = make(1,"abc")
        exact = next(v for v in audit.edges(r,rev,"type") if v[1]=="same_prompt")
        self.assertEqual(exact[3].tolist(),[[[False,True],[False,False]]])
        r[1]["support_view_ids"]=["other"]
        self.assertEqual(list(audit.edges(r,rev,"type")),[])

    def test_first_token_and_ties(self):
        ids = list(audit.ar.swap.MENUS["loc"])
        def make(i):
            seq=ids[i:]+ids[:i]
            return dict(view_id="x",questions=dict(loc=dict(semantic_answer=ids[0],
                question_id=i,option_ids=dict(zip("ABCDE",seq)),letters=list("ABCDE"))))
        p = {0:dict(pred=" A",option_order=ids,logits=[1,1,3,0,0]),
             1:dict(pred="E",option_order=ids[1:]+ids[:1],logits=[0,0,1,0,2])}
        _,z,m = audit.decoded([make(0)],{"x":make(1)},p,"loc")
        self.assertEqual(z[0,:,0].tolist(),[1,2])
        self.assertTrue(m["unique_mean"][0])
        self.assertFalse(m["unique_both"][0])
        self.assertFalse(m["actual_both"][0])
        self.assertEqual(m["invalid"][0],.5)

    def test_shared_units(self):
        rows = [dict(category=a) for a in "AAABB"]
        units = np.array([[0,1],[0,2],[3,4]])
        val = next(audit.ar.estimates(rows,units,dict(ok=np.array([1,1,0])),100,42))
        self.assertEqual((val["images"],val["n"],val["products"]),(5,3,2))
        self.assertEqual((val["mean"],val["macro"]),(2/3,.5))
        self.assertEqual(audit.contrasts("map-weak"),["","map-task","map-point"])


if __name__=="__main__":
    unittest.main()
