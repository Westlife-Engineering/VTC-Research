"""Synthetic D129 checks. The reference enumerates subsets, never win/loss counts."""
import itertools as it
import unittest

import numpy as np

from prefix_bound import front, join, target


def counts(inputs, selected):
    y, tiny, long, short = inputs
    calls = [short[i] if i in selected else long[i] for i in range(len(y))]
    return tuple(sum(bool(call and keep) for call, keep in zip(calls, mask))
                 for mask in (~y, y, tiny))


def skyline(points):
    points = set(points)
    return {(f,p,t) for f,p,t in points
            if not any(g <= f and r >= p and u >= t and (g,r,u) != (f,p,t)
                       for g,r,u in points)}


def vectors(kinds, long, short):
    types = np.array(kinds)
    return types > 0, types == 2, np.array(long, bool), np.array(short, bool)


class PrefixBound(unittest.TestCase):
    def compare(self, inputs, q):
        n = len(inputs[0])
        expected = skyline(counts(inputs, subset) for subset in it.combinations(range(n), q))
        actual = front(*inputs, np.int64(q))
        self.assertEqual(set(actual), expected)
        for point, selected in actual.items():
            self.assertIsInstance(selected, tuple)
            self.assertEqual(len(selected), q)
            self.assertEqual(tuple(sorted(set(selected))), selected)
            self.assertTrue(all(type(i) is int and 0 <= i < n for i in selected))
            self.assertTrue(all(type(k) is int for k in point))
            self.assertEqual(counts(inputs, selected), point)

    def test_exhaustive(self):
        # Every triple of types, every pair of binary decisions, all quotas.
        for n in range(4):
            for types in it.product(range(3), repeat=n):
                for bits in it.product((0,1), repeat=2*n):
                    inputs = vectors(types, bits[:n], bits[n:])
                    for q in range(n+1):
                        self.compare(inputs,q)

    def test_forced_tradeoff_both_directions(self):
        y = np.array([True,True,True,False,False])
        tiny = np.array([True,True,False,False,False])
        expected = {(0,1,1),(1,2,2),(2,3,2)}
        for inputs,q in (((y,tiny,~y,y),3), ((y,tiny,y,~y),2)):
            self.assertEqual(set(front(*inputs,q)), expected)
            self.compare(inputs,q)

    def test_ties_and_read_only(self):
        # One short win, one long win and four ties, including both-wrong examples.
        inputs = vectors([2,0,0,2,1,0], [0,0,1,0,1,0], [1,1,1,0,1,0])
        for v in inputs:
            v.flags.writeable = False
        for q in range(7):
            self.compare(inputs,q)
            if 1 <= q <= 5:
                self.assertEqual(set(front(*inputs,q)), {(1,2,1)})
        self.assertEqual(front(*vectors([],[],[]),0), {(0,0,0):()})

    def test_random_strata_and_join(self):
        rng = np.random.default_rng(42)
        for _ in range(10):
            strata = []
            all_points = []
            for n in (4,0,6,8):
                inputs = vectors(rng.integers(3,size=n), *rng.integers(2,size=(2,n)))
                q = n//2
                self.compare(inputs,q)
                strata.append(front(*inputs,q))
                all_points.append({counts(inputs,c) for c in it.combinations(range(n),q)})
            sums = {tuple(map(sum,zip(*batch))) for batch in it.product(*all_points)}
            result = join(strata)
            self.assertEqual(set(result), skyline(sums))
            for point, keys in result.items():
                self.assertEqual(len(keys), len(strata))
                self.assertEqual(point,tuple(map(sum,zip(*keys))))
                self.assertTrue(all(k in table for table,k in zip(strata,keys)))

    def test_join_preserves_stratum_order_and_has_no_cap(self):
        self.assertEqual(join([]), {(0,0,0):()})
        # Even the minimum FP total violates the target. Retain the costly high-TP end.
        tables = [{(i,0,0):(),(i+1,1,1):()} for i in range(30)]
        result = join(tables)
        baseline = sum(range(30))
        self.assertEqual(set(result), {(baseline+i,i,i) for i in range(31)})
        for k,seq in result.items():
            self.assertTrue(all(pt in table for table,pt in zip(tables,seq,strict=True)))
            self.assertEqual(k,tuple(map(sum,zip(*seq))))
        self.assertEqual(target(result,max_fp=0,min_tp=30), (baseline+30,30,30))

    def test_target_priority(self):
        # On infeasibility violation outweighs tiny, then each remaining tie breaker.
        table = {(0,2,2):(),(1,6,1):(),(3,8,7):()}
        self.assertEqual(target(table,max_fp=0,min_tp=6), (1,6,1))
        self.assertEqual(target(table,max_fp=1,min_tp=2), (0,2,2))
        self.assertEqual(target({(0,4,1):(),(1,5,1):()},max_fp=1,min_tp=4), (1,5,1))
        self.assertEqual(target({(1,4,1):(),(0,4,1):()},max_fp=1,min_tp=4), (0,4,1))

    def test_invalid(self):
        x = np.array([False,True])
        for q in (True,np.bool_(False),-1,3,1.0,None):
            with self.assertRaises(ValueError):
                front(x,x,x,x,q)
        for bad in (x.astype(int), x[:,None], x[:1], np.ma.array(x), np.array(True)):
            with self.assertRaises(ValueError):
                front(x,x,bad,x,1)
        with self.assertRaises(ValueError):
            front(x,~x,x,x,0)
        for bad in ({}, {(-1,2,0):()}, {(0,1,2):()}, {(0,3):()}, {(True,2,1):()}):
            with self.assertRaises(ValueError):
                join([bad])
            with self.assertRaises(ValueError):
                target(bad,max_fp=1,min_tp=1)


if __name__ == "__main__":
    unittest.main()
