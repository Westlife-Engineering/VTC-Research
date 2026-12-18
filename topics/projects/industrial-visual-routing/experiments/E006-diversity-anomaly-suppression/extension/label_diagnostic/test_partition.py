"""Brute force all assignments and pairwise ties. Scores of images remain attached."""
from itertools import combinations
import unittest
import numpy as np
from partition import decompose, evaluate, marginal, win_sums


def check_full(y,g,values):
    n=len(y)
    cuts=np.arange(-2.,3.)
    alarms=(values[None]>cuts[:,None,None]).astype(float)
    cuts0=np.stack((alarms[1],alarms.mean(0)))
    result,mass,wins=evaluate(values,y,g,cuts0)
    all_results=[[] for i in range(4)]
    pair_rows=[[] for i in range(4)]
    rates=[[] for i in range(4)]
    for ids in combinations(range(n),int(g.sum())):
        h=np.zeros(n,int)
        h[list(ids)]=1
        scores=values[np.arange(n),h]
        table=np.zeros((2,2))
        num=np.zeros((2,2))
        for a in np.flatnonzero(y>0):
            for b in np.flatnonzero(y==0):
                table[h[a],h[b]]+=1
                num[h[a],h[b]]+=(1. if scores[a]>scores[b] else .5 if scores[a]==scores[b] else 0.)
        auc=num.sum()/table.sum()
        record=np.array([[int((scores[m]>t).sum()) for m in (y==1,y==0,y>0)]+[auc] for t in cuts])
        for i,part in enumerate((np.zeros(n),y>0,y,np.arange(n))):
            if all(h[part==b].sum()==g[part==b].sum() for b in np.unique(part)):
                all_results[i].append(np.vstack((record[1],record.mean(0))))
                pair_rows[i].append(table.ravel()/table.sum())
                rates[i].append(num.ravel()/table.sum())
    for k in range(4):
        np.testing.assert_allclose(result[:,k],np.mean(all_results[k],axis=0),atol=1.e-13,rtol=0)
        np.testing.assert_allclose(mass[k],np.mean(pair_rows[k],axis=0),atol=1.e-13,rtol=0)
        np.testing.assert_allclose(wins[k],np.mean(rates[k],axis=0),atol=1.e-13,rtol=0)
    for e in decompose(result):
        np.testing.assert_allclose(e.sum(0),result[0,-1]-result[1,0],rtol=0,atol=1.e-13)
    return result


class TestAssignments(unittest.TestCase):
    def setUp(self):
        self.r=np.random.default_rng(53)

    def test_total(self):
        for n in range(2,10):
            for _ in range(5):
                y=np.r_[0,1,self.r.integers(0,3,size=n-2)]
                check_full(y,self.r.random(n)<.5,self.r.integers(-2,3,size=(n,2)))

    def test_no_micro(self):
        y=np.array([2,0,2,0,2,0,0])
        r=check_full(y,y==2,self.r.integers(-3,3,size=(len(y),2)))
        self.assertTrue((r[:,:,0]==0).all())
        np.testing.assert_allclose(r[:,1],r[:,2])

    def test_tie(self):
        y=np.repeat([0,1,2],2)
        r=check_full(y,self.r.random(6)<.5,np.zeros((len(y),2)))
        np.testing.assert_allclose(r[:,:,3],.5)

    def test_fixed(self):
        y=np.repeat([0,1,2],2)
        for g in [np.ones(6,bool),np.zeros(6,bool)]:
            r=check_full(y,g,self.r.integers(-3,4,size=(len(y),2)))
            np.testing.assert_allclose(np.diff(r,axis=1),0.)

    def test_wins(self):
        wins=win_sums(np.array([-2.,-1.,3.,4.]),np.array([-1.,3.,3.]),np.array([[1.,.25,.75],[0.,0.,0.]]))
        np.testing.assert_array_equal(wins,[[0.,.5,1.5,2.],[0.,0.,0.,0.]])

    def test_protect(self):
        for y in (np.full(5,1),np.array([0,1,2,3,4]),np.zeros(5)):
            with self.assertRaises(Exception):
                marginal(y,np.zeros(5,bool))

    def test_class_counts(self):
        y=np.array([0,0,1,1,2,2])
        g=np.array([1,1,0,1,0,0],bool)
        q=marginal(y,g)[:,:,1]
        np.testing.assert_allclose(q[0],.5)
        np.testing.assert_allclose(q[1],[1,1,.25,.25,.25,.25])
        np.testing.assert_allclose(q[2],[1,1,.5,.5,0.,0.])

    def test_no_incoming_strength(self):
        y=np.array([0,0,1,1,2,2])
        g=np.array([1,1,0,1,0,0],bool)
        v=np.tile(np.array([0,2,-1,2,-1,0])[:,None],(1,2))
        r=check_full(y,g,v)
        np.testing.assert_allclose(np.diff(r,axis=1),0.,atol=1.e-12)


if __name__=='__main__':
    unittest.main()
