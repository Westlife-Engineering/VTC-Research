"""K5b CPU checks against explicit product copies and reused match endpoints."""
import itertools
import unittest

import numpy as np

from lt import share_strata as a


def toy():
    keys = [("a",1,"visible"),("a",1,"normal"),("a",1,"normal"),("a",2,"invisible"),
            ("b",1,"normal"),("b",1,"visible"),("b",2,"visible"),("b",3,"invisible")]
    rows = [dict(category=p,camera=c,support_view_ids=[p+str(c)],visibility=s) for p,c,s in keys]
    old = np.array([1.,1.,2.,.5,1.,0.,2.,3.])
    new = np.array([2.,2.,1.,.5,0.,2.,1.,3.])
    return rows,old,new


class Strata(unittest.TestCase):
    def test_partition(self):
        rows,_,_ = toy()
        _,_,_,i,j,l = a.partition(rows)
        self.assertEqual((len(i),len(j)),(15,15))
        self.assertEqual(np.bincount(l).tolist(),[8,4,3])
        rows[1]["support_view_ids"] = ["mismatch"]
        with self.assertRaises(ValueError):
            a.partition(rows)

    def test_shifts_and_ties(self):
        rows,x,y = toy()
        _,_,g,i,j,_ = a.partition(rows)
        s,mean = a.shifts(x,y,g,i,j)
        np.testing.assert_array_equal(s[:,0],a.credit(x[i]-x[j]))
        np.testing.assert_array_equal(s[:,1],a.credit(y[i]-y[j]))
        np.testing.assert_array_equal(s[:,2],s[:,5]+s[:,6])
        self.assertTrue(np.all(s[g[i]==g[j],5]==0))
        self.assertIn(.5,s[:,0])
        fixed,_ = a.shifts(x,x+np.where(g==0,2.,-1.),g,i,j)
        np.testing.assert_array_equal(fixed[:,2],fixed[:,5])
        self.assertTrue(np.all(fixed[:,6]==0))
        np.testing.assert_array_equal(mean,[.25,0.])

    def test_product_copy_law(self):
        rows,x,y = toy()
        _,_,g,i,j,_ = a.partition(rows)
        s,_ = a.shifts(x,y,g,i,j)
        weights = np.array([[1,1],[2,1],[3,0],[0,2]])
        count,total = a.replicate(s,g[i],g[j],weights)
        for k,w in enumerate(weights):
            u,v = np.unique(i),np.unique(j)
            edges = list(itertools.product(np.repeat(u,w[g[u]]),np.repeat(v,w[g[v]])))
            self.assertEqual(count[k],len(edges))
            self.assertEqual(total[k,2],sum(a.credit(y[b]-y[c])-a.credit(x[b]-x[c]) for b,c in edges))
        self.assertEqual(count[-1],4*2*2)

    def test_shared_denominator(self):
        rows,x,y = toy()
        _,_,g,i,j,l = a.partition(rows)
        s,_ = a.shifts(x,y,g,i,j)
        block = list(a.results(s,g,i,j,l,100,17))
        self.assertAlmostEqual(sum(r["weight"] for r in block[1:4]),1.)
        self.assertAlmostEqual(sum(r["contribution"] for r in block[1:4]),block[0]["delta"])
        self.assertEqual(block[0]["reps"],100)
        self.assertLess(block[1]["reps"],100)
        self.assertIsNone(block[1]["lo_once"])

    def test_recoupling(self):
        rows,x,y = toy()
        _,_,g,i,j,l = a.partition(rows)
        z,_ = a.shifts(x,y,g,i,j)
        score = np.column_stack((z[:,:3],(y-x)[i]-(y-x)[j]))
        r = a.recouple(score,g,i,j,l==2,100,22)
        a_pos = np.array([0,0,5])
        b_neg = np.array([1,2,4])
        def rank(values):
            return np.mean(a.credit(values[a_pos,None]-values[b_neg][None,:]))
        self.assertEqual((r["crossed"],r["distinct_crossed"]),(9,6))
        self.assertAlmostEqual(r["crossed_delta"],rank(y)-rank(x))
        self.assertAlmostEqual(r["margin_gain"],(y-x)[a_pos].mean()-(y-x)[b_neg].mean())
        score[0,-1] += 1.
        with self.assertRaises(ValueError):
            a.recouple(score,g,i,j,l==2,100,22)


if __name__=="__main__":
    unittest.main()
