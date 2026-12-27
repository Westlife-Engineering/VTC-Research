"""D63 synthetic tests. Includes a triple redundancy counterexample with ties."""
from itertools import combinations
import unittest

import numpy as np

from subset_removal import Family,subsets,report


def dense(n,ids):
    return Family(n,set(ids),set(combinations(sorted(ids),2)))


def full(d):
    x=np.zeros((4,576),np.float32)
    x[1:]=d.min(0).max(-1)
    return x


class TestSubsets(unittest.TestCase):
    def test_enumerate(self):
        e={(0,1),(1,2),(0,2),(2,3)}
        self.assertEqual(subsets(range(5),e),[(),(0,),(1,),(2,),(3,),(4,),(0,1),(0,2),(1,2),(2,3),(0,1,2)])
        self.assertEqual(subsets([],set()),[()])
        with self.assertRaises(AssertionError):
            subsets({0,1},{(0,2)})

    def test_prefix(self):
        d=np.ones((6,3,576,4),np.float32)
        d[:3]=0
        g=dense(6,[0,1,2])
        y=g.maps(full(d),d,audit=True)
        self.assertEqual(y[:-1].sum(),0)
        self.assertTrue((y[-1,1:]==1).all())

    def test_full_donors(self):
        g=dense(32,[0,2,15,19,31])
        d=np.random.default_rng(63).integers(0,10,(32,3,576,4)).astype(np.float32)/8.
        for omit in [None,0,19,31,17]:
            x=d.copy()
            if omit is not None:x[omit]=np.inf
            y=g.maps(full(x),x,omit,audit=True)
            self.assertEqual(len(y),32)
            for j,t in enumerate(g.sets):
                keep=[i for i in range(32) if i not in t]
                self.assertTrue(np.array_equal(y[j],full(x[keep])))

    def test_hierarchy(self):
        g=dense(8,range(5))
        changed=np.zeros(len(g.sets),bool)
        changed[g.idx[0,1,2]]=True
        changed[-1]=True
        result=g.hereditary(changed)
        self.assertEqual(sum(result["minimal"]),1)
        self.assertEqual(sum(result["restored"]),2)
        self.assertEqual(sum(result["closed"]),28)
        self.assertTrue(result["minimal"][g.idx[0,1,2]])

    def test_actions(self):
        g=dense(6,range(3))
        items=[dict(role="calibration" if i>=2 else "A",label=int(i==0),tiny=i==0) for i in range(22)]
        vals=np.zeros((2,8,22))
        vals[0,7,0]=vals[1,7,0]=2.
        actions=np.zeros((2,22));actions[1,0]=1
        rows,totals=report("test/p",g,items,vals,actions)
        self.assertEqual(len(rows),7)
        self.assertEqual(totals[-1]["tiny_rescued"],1)
        self.assertEqual(totals[-1]["minimal"],1)
        self.assertEqual(totals[1]["combined_alarm"],0)
        vals[0,4,1]=2.
        with self.assertRaises(AssertionError):
            report("test/p",g,items,vals,actions)


if __name__=="__main__":unittest.main()
