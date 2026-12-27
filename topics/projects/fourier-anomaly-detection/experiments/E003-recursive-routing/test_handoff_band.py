"""Synthetic test of a selective binary path, against scalar tuple comparisons."""
from itertools import product
import unittest

import numpy as np

import handoff_band as h


class Handoff(unittest.TestCase):
    def test_edges(self):
        self.assertEqual(h.bounds(np.arange(32)), (28.,31.))
        self.assertEqual(h.bounds(np.arange(12)), (10.,11.))
        self.assertEqual(h.bounds(np.ones(32)), (1.,1.))
        self.assertEqual(h.segments([0,1,2,3,4],(1.,3.)).tolist(),[0,0,1,1,2])
        with self.assertRaises(ValueError):
            h.bounds([np.nan])
        with self.assertRaises(ValueError):
            h.keys([1,2], [0], (1.,1.))
        with self.assertRaises(ValueError):
            h.fit((np.ones(3),np.ones(3)),np.zeros((2,3),int))

    def test_ties_resampling_and_realized_calls(self):
        rng = np.random.default_rng(9)
        n = 25
        for i in range(20):
            x,z,u,v = rng.integers(-10,11,(4,n))
            weights = rng.integers(0,4,(8,n))
            for edges in ((0,9),(4,10),(5,5),(10,11),(-2,5),(-12,11)):
                def key(a,b):
                    return (0,a) if a<=edges[0] else ((1,b) if a<=edges[1] else (2,a))
                q = [key(a,b) for a,b in zip(x,z)]
                c = [key(a,b) for a,b in zip(u,v)]
                query = h.keys(x,z,edges)
                train = h.keys(u,v,edges)
                cut = h.fit(train,weights)
                alarm = h.alarm(query,cut)
                ranks = h.ranks(query)
                self.assertEqual(ranks.tolist(),[sorted(set(q)).index(k) for k in q])
                base = h.alarm(h.keys(x,x,edges),h.fit(h.keys(u,u,edges),weights))
                for j,w in enumerate(weights):
                    bag = sorted(vv for vv,k in zip(c,w) for _ in range(k))
                    kth = len(bag)-len(bag)//20-1
                    self.assertEqual((cut[0][j],cut[1][j]),bag[kth])
                    self.assertEqual(alarm[j].tolist(), [k>bag[kth] for k in q])
                    self.assertEqual(base[j].tolist(), (x>np.sort(np.repeat(u,w))[kth]).tolist())
                    requested = []
                    def late(ix):
                        requested.extend(ix)
                        return z[ix]
                    y,used = h.decide(x, edges, cut[0][j], cut[1][j], late)
                    self.assertEqual(requested,np.flatnonzero(used).tolist())
                    np.testing.assert_equal(y,alarm[j])
                    np.testing.assert_equal(base[j][~used],y[~used])
                    if cut[0][j]!=1:
                        self.assertEqual(len(requested),0)

    def test_shuffling_reference(self):
        y = np.array([1,1,1,0,1,0,0,0],bool)
        active = np.array([1,1,1,1,1,1,0,0],bool)
        group = np.array(["A","A","B","B","C","D","C","B"])
        results = []
        for swap, u, v, single in product(range(2),repeat=4):
            blocks = [y[:2][::1-2*u],y[2:4][::1-2*v]]
            if swap:
                blocks = blocks[::-1]
            results.append(np.concatenate([*blocks,y[4:6][::1-2*single],y[6:]]))
        np.testing.assert_equal(h.shuffled(y,active,group),np.mean(results,axis=0))
        np.testing.assert_equal(h.shuffled(y,~np.ones(8,bool),group),y)
        np.testing.assert_allclose(h.shuffled(y,np.ones(8,bool),np.arange(8)),y.mean())

    def test_early_exit(self):
        def forbid(ix):
            raise AssertionError("unneeded late call")
        x = [-100,0,1,2,3,4]
        for k,v in [(0,-100),(2,3)]:
            alarms, use = h.decide(x,(0,2),k,v,forbid)
            self.assertFalse(use.any())
            self.assertEqual(alarms.tolist(), [i>v for i in x])
        with self.assertRaises(ValueError):
            h.decide(x,(0,2),1,0,lambda ix: [1.])


if __name__ == "__main__":
    unittest.main()
