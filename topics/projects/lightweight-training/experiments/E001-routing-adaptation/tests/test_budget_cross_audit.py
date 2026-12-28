import unittest

import numpy as np

from lt import budget_cross_audit as audit


class CrossTest(unittest.TestCase):
    def test_factorial(self):
        values = []
        for deploy,code in audit.ca.GRID.values():
            train = int(code[1:])
            values.append(3*(train==16) - 2*(deploy==16) + 5*(train==deploy)
                          + 8*(deploy==16 and code[0]=="p"))
        out = audit.factorial(values)
        np.testing.assert_array_equal(out[0,4:], [1,3,-2,5])
        np.testing.assert_array_equal(out[1,4:], [9,3,6,5])
        np.testing.assert_array_equal(out[2,4:], [8,0,8,0])
        np.testing.assert_array_equal(out[:,4], out[:,5]+out[:,6])

    def test_constant_letter_bias(self):
        m = np.tile([2.,-2.],(2,8,1))
        pair = audit.ranking(m,np.array([1,-1]),m>0,m*0,np.array([0]),np.array([1]),True)
        for k,x in dict(auc=.5,original_auc=1,reverse_auc=0,same_cost=0,opposite_cost=.5,
                        both_first=0,both_strict=0).items():
            np.testing.assert_array_equal(pair[k],x)

    def test_opposing_menu_response(self):
        m = np.repeat(np.array([[[3.,-1.]],[[0.,0.]]]),8,axis=1)
        pair = audit.ranking(m,np.array([-1,-1]),m>0,m*0,np.array([0]),np.array([1]),True)
        for k,x in dict(auc=1,original_auc=0,reverse_auc=1,same_cost=-1,opposite_cost=0,
                        gap=1,robust_gap=-1,both_first=0).items():
            np.testing.assert_array_equal(pair[k],x)

    def test_product_resampling(self):
        left = ["a","a","b"]
        right = ["a","b"]
        i,j = np.indices((3,2)).reshape(2,-1)
        data = np.arange(48).reshape(3,2,8)
        p,q = np.asarray(left)[i],np.asarray(right)[j]
        w = audit.ca.draws(left+right,100,88)
        full = audit.ca.cross(w[:,:3],w[:,3:],data)
        np.testing.assert_allclose(audit.draws(dict(x=data[i,j]),p,100,88,q)[:,0],full)
        mask = p==q
        matched = audit.ca.matched(w[:,:3],w[:,3:],mask.reshape(3,2),data,True)
        np.testing.assert_allclose(audit.draws(dict(x=data[i,j][mask]),p[mask],100,88)[:,0],matched)
        rows = list(audit.summarize("d","s","only",dict(x=data[0,:]),["a","a"],50,42))
        self.assertTrue(all(r["valid"]==0 and r["diagonal_lo"] is None for r in rows))

    def test_selection(self):
        def slot(idx):
            return dict(idx=idx,sources=[[i] for i in idx],meta=dict(selected_wide=[1.]*len(idx)))
        full = slot(list(range(64)))
        self.assertEqual(audit.selected(slot(list(range(16))),full),(0,[8,8,0,0],[32,32,0,0],True))
        with self.assertRaisesRegex(ValueError,"nested"):
            audit.selected(slot(list(range(1,17))),full)

    def test_empty_option_and_ties(self):
        q = dict(letters=list("ABCDE"),semantic_answer="upper-right")
        order = [*audit.QUADS,audit.NONE]
        a = dict(option_order=order,pred="E",logits=[2,2,1,1,4])
        b = dict(option_order=order[2:]+order[:2],pred="E",logits=[1,1,2,1,4])
        ans = audit.location(q,a,b)
        self.assertEqual((ans["loc_named"],ans["loc_first"],ans["loc_both"]),(.5,.5,False))
        self.assertEqual((ans["loc_unique"],ans["loc_both_unique"]),(True,False))
        self.assertEqual(ans["loc_minus_blank"],0)

    def test_pair_failures_and_reuse(self):
        i,j = np.array([0,1,1]),np.array([2,2,3])
        products = np.array(["p"]*4)
        m = np.ones((4,8,2))
        yes = m.copy()
        yes[2:] = 0
        yes[2,audit.ORDER[0],0] = 1
        yes[0,audit.ORDER[0],0] = 0
        scores = audit.ranking(m,np.ones(4),yes,m*0,i,j,True)
        rec,_ = audit.transitions("d","t",scores,products,i,j,yes,m*0)
        self.assertEqual((rec["lost"],rec["lost_neg"],rec["lost_both"],rec["lost_right"]),(2,1,1,1))
        self.assertEqual((rec["left_both_first"],rec["right_both_first"]),(-.75,-.5))

    def test_common_products(self):
        d = audit.transfer(np.array(["a","b","b"]),{"gap":np.array([[1],[3],[5]])})
        self.assertEqual(d["a"]["gap"][0],1)
        self.assertEqual(d["b"]["gap"][0],4)
