import unittest
from collections import Counter

import numpy as np

from lt import product_exposure_audit as ip


class ProductExposureAudit(unittest.TestCase):
    def test_labels_and_budget(self):
        values = dict(a=9,b=1,m=5,n=3)
        self.assertEqual(ip.exposure(values,"b"),[1,9,5,3])
        x = np.zeros((2,2,4))
        x[0,0] = ip.exposure(values,"a")
        x[0,1] = 1
        x[1,0] = 2
        x[1,1] = 4
        terms = ip.budget(x)
        np.testing.assert_array_equal(terms["matched16_minus64"],[5,-3,1,-1])
        np.testing.assert_array_equal(terms["interaction"],[10,2,6,4])
        result = ip.contrasts(terms["matched16_minus64"])
        self.assertEqual(result["mixed"],0)
        self.assertEqual(result["concentrated_minus_excluded"],8)
        self.assertEqual(result["mixed_minus_excluded"],3)

    def test_auc_model_shift_and_mixed_order(self):
        # Two perfectly ranked products with a model-dependent shift.
        products = ["p","p","q","q"]
        labels = [1,0,1,0]
        ids,w = ip.weights(products,dict(p="a",q="b"),20,42)
        self.assertTrue((w==1).all())
        x = np.array([[1,2],[0,9],[11,2],[10,9]],dtype=float)
        first,second = ip.rank_grid(x,labels,products,ids,w)
        self.assertEqual((first[0],second[0]),("AUROC_pool","AUROC_product"))
        self.assertEqual((first[3],second[3]),(4,2))
        np.testing.assert_array_equal(first[1][0],[.75,0])
        np.testing.assert_array_equal(second[1][0],[1,0])
        self.assertEqual(second[1][0].mean(),.5)
        # Ranking the averaged scores instead gives zero.
        _,wrong = ip.rank_grid(x.mean(axis=1,keepdims=True),labels,products,ids,w)
        self.assertEqual(wrong[1][0,0],0.)

    def test_auc_ties_and_missing_negatives(self):
        ids,w = ip.weights(["p","q"],dict(p="a",q="a"),100,8)
        v = list(ip.rank_grid(np.ones((3,1)),[True,False,True],["p","p","q"],ids,w))
        self.assertTrue((v[1][1]==.5).all())
        self.assertEqual(v[1][2],["p"])
        self.assertLess(len(v[1][1]),len(w))

    def test_balanced_cluster_resampling(self):
        ids,w = ip.weights(list("aabbccdd"),dict(a="a",b="a",c="b",d="b"),200,7)
        self.assertEqual(ids,list("abcd"))
        self.assertTrue((w[:,:2].sum(1)==2).all() and (w[:,2:].sum(1)==2).all())
        self.assertEqual(ip.modal(Counter(a=3,b=3,c=1),"a"),.5)
        self.assertEqual(ip.modal(Counter(a=3,b=3,c=1),"d"),0.)

    def test_schedule_mutation(self):
        states = ["normal","visible","visible","invisible"]*360
        parts = {a:[dict(visibility=s,category=a,group_id=(a,i)) for i,s in enumerate(states)] for a in "ab"}
        for k,offset in (("m",0),("n",1)):
            parts[k] = [parts["ab"[(i//4+offset)%2]][i] for i in range(1440)]
        ip.rotation(parts,dict(a="a",b="b"))
        parts["m"][2],parts["m"][1] = parts["m"][1],parts["m"][2]
        with self.assertRaises(ValueError):
            ip.rotation(parts,dict(a="a",b="b"))

    def test_original_draw(self):
        parts,side,panels,common,meta = ip.design()
        self.assertEqual(meta["counts"],[3072,120,384,118])
        self.assertEqual(meta["common_visible"],186)
        self.assertEqual(len(common),24)
        self.assertEqual(len(side),24)
        self.assertEqual(len(panels),2)
        self.assertEqual(len(set.intersection(*({r["group_id"] for r in a} for a in parts.values()))),0)


if __name__=="__main__":
    unittest.main()
