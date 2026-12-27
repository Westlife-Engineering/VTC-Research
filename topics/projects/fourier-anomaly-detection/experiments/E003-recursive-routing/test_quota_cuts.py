"""D130. Direct subset enumeration and replay, independent of the count reduction."""
from itertools import combinations, product
import unittest

import numpy as np

from quota_cuts import cuts


def _value(a, b, selected):
    use = set(selected)
    return sorted(b[i] if i in use else v for i,v in enumerate(a))[-1-len(a)//20]


def _brute(a, b, high):
    low, upper = ([i for i,h in enumerate(high) if h == flag] for flag in (False,True))
    return {_value(a,b,x+y) for x in combinations(low,len(low)//2)
            for y in combinations(upper,len(upper)//2)}


class QuotaCuts(unittest.TestCase):
    def check(self, a, b, high, expected=None):
        actual = cuts(a,b,high)
        if expected is None:
            expected = _brute(a.tolist(),b.tolist(),high.tolist())
        self.assertEqual(set(actual), expected)
        for t, selected in actual.items():
            self.assertIs(type(t), float)
            self.assertIsInstance(selected, tuple)
            self.assertEqual(tuple(sorted(set(selected))),selected)
            self.assertTrue(all(type(i) is int and 0 <= i < len(a) for i in selected))
            for mask in (~high,high):
                self.assertEqual(sum(int(mask[i]) for i in selected),int(mask.sum())//2)
            self.assertEqual(_value(a.tolist(),b.tolist(),selected), t)
        return actual

    def test_all_binary_tables(self):
        for n in range(1,4):
            for bits in product((0,1),repeat=3*n):
                self.check(np.array(bits[:n],float),np.array(bits[n:2*n],float),
                           np.array(bits[2*n:],bool))

    def test_one_swap_can_skip_an_observed_value(self):
        # Only the first two rows share H. A single exchange changes the
        # order statistic from 1 to 3 without ever exposing the observed 2.
        for n in (2,20,40,48,724):
            a = np.full(n,-1.)
            a[:2] = (3,1)
            a[2:2+n//20] = 4.
            b = a.copy()
            b[:2] = (1,2)
            h = np.arange(n) < 2
            self.check(a,b,h,{1.,3.})
            self.check(a,b,~h,{1.,3.})

    def test_maximal_tie_count_needed(self):
        # k=2. At t=1, all choices have zero strict alarms. Only two
        # specific H rows plus the fixed L tie can reach the cutoff.
        a = np.zeros(40)
        a[4] = 1.
        b = a.copy()
        b[2:4] = 1.
        h = np.arange(40)<4
        result = self.check(a,b,h,{0.,1.})
        self.assertEqual(result[1.][:2], (2,3))
        c = np.full(48, 2.5, np.float32)
        self.check(c,c,np.zeros(48,bool),{2.5})

    def test_random_ties_with_nonzero_tail_budget(self):
        rng = np.random.default_rng(42)
        for n in (4,5,7,10,20,21):
            a,b = rng.integers(-2,3,size=(2,n)).astype(float)
            h = rng.permutation(n) < n//2
            self.check(a,b,h)

    def test_adjacent_binary64_and_readonly(self):
        a = np.array([np.nextafter(1.,2.),1.])
        b = np.array([1.,1.], np.float32)
        h = np.ones(2,bool)
        for arr in (a,b,h):
            arr.flags.writeable = False
        self.check(a,b,h,{1.,float(a[0])})
        self.check(a[::-1],b[::-1],h[::-1])

    def test_reject_invalid(self):
        a = np.ones(2)
        h = np.zeros(2,bool)
        for bad in (np.array([np.inf,1.]),np.array([1.,np.nan]),a.astype(int),
                    a[:,None],a[:1],np.ma.array(a)):
            with self.assertRaises(ValueError):
                cuts(a,bad,h)
        for bad in (h.astype(int),h[1:],h[:,None]):
            with self.assertRaises(ValueError):
                cuts(a,a,bad)
        with self.assertRaises(ValueError):
            cuts(a[:0],a[:0],h[:0])


if __name__ == "__main__":
    unittest.main()
