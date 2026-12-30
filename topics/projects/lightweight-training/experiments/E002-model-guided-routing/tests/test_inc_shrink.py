"""B4 only. Synthetic CPU tensors and deterministic controls."""
import copy
import itertools
import unittest
from collections import Counter

import torch

from e002 import inc_shrink as b4, inc_shrink_check as check
from e002.inc_routes import route as native


class TestShrink(unittest.TestCase):
    def test_no_product_contamination(self):
        normal = [("A", [7., 8.]), ("B", [1., 5.]), ("C", [2., 2.])]
        self.assertEqual(b4.percentiles([1., 4.], normal, "A"), [.25, .5])
        normal[0] = ("A", [-99., -99.])
        self.assertEqual(b4.percentiles([1., 4.], normal, "A"), [.25, .5])
        with self.assertRaises(ValueError):
            b4.percentiles([0], normal[:1], "A")

    def test_donor_excludes_both_sides(self):
        def pair(i):
            return dict(normal={"view_id": str(i)+"N"}, visible={"view_id": str(i)+"V"},
                        camera="C1", product="A", batch=i//3)
        pairs = [pair(i) for i in range(6)]
        donors = b4.donors(pairs)
        self.assertEqual(donors, b4.donors(pairs[::-1]))
        for i, j in donors.items():
            self.assertNotEqual(i[0], j[0])
            self.assertEqual(int(i[0])//3, int(j[0])//3)
        with self.assertRaises(ValueError):
            b4.donors(pairs[:4])

    def test_optimal_assignment(self):
        for a, cap in [([1,2,3,4,5], [1,4,3,5,5]), ([4,3,2,1], [4,3,2,1]), ([1,2,1,4], [5]*4)]:
            shuffled = [a[i] for i in b4.redistribute(a, cap)]
            def distance(x):
                return sum(abs(i-j) for i,j in zip(a,x))
            best = max(distance(x) for x in itertools.permutations(a) if all(i<=c for i,c in zip(x,cap)))
            self.assertEqual(sorted(a), sorted(shuffled))
            self.assertTrue(all(i<=c for i,c in zip(shuffled,cap)))
            self.assertEqual(distance(shuffled), best)
        with self.assertRaises(ValueError):
            b4.redistribute([1, 2], [1, 1])

    def test_source_multiplicity_and_identity(self):
        ids = [1, 2, 3, 1, 1, 1]
        wrong = b4.wrong_sources(ids, "q")
        self.assertEqual(Counter(wrong), Counter(ids))
        self.assertEqual(sum(i==j for i,j in zip(wrong,ids)), 2)
        x = torch.eye(5, dtype=torch.bfloat16)
        y, stats = b4.rotate(x, x, [0.]*5)
        self.assertTrue(torch.equal(y,x))
        self.assertEqual(sum(stats["changed"]), 0)
        with self.assertRaises(ValueError):
            b4.rotate(x, x, [.1]*5)

    def test_protocol(self):
        g = torch.Generator().manual_seed(3)
        q, z = torch.randn(2, 576, 40, generator=g, dtype=torch.bfloat16)
        x = dict(z=q, dev=torch.randn(len(b4.TAPS), 576, generator=g))
        cells, values = b4.ranked(x)
        p = [i/23 for i in range(24)]
        entry = dict(cells=cells, values=values, p=p, sha="foo")
        donor = dict(p=list(reversed(p)))
        x["b4"] = entry, donor["p"], "bar"
        original = native("k24.avg64", x, z, "q")
        data = {}
        for mode in b4.MODES:
            result = b4.route(b4.PREFIX + mode, x, z, "q")
            for i in (0, 1, 3):
                self.assertTrue(torch.equal(original[i], result[i]))
            if mode == "native":
                self.assertTrue(torch.equal(original[2], result[2]))
            else:
                self.assertFalse(torch.equal(original[2], result[2]))
            sel = result[-1]
            sel["source_hash"] = "foo"
            data[mode] = sel["expression"]
            check.geometry(sel, entry, donor, "q", mode, "bar")
        for expr in data.values():
            check.matched_control(expr, data["shrink"])
        corrupt = copy.deepcopy(sel)
        corrupt["expression"]["p"][0] += .3
        with self.assertRaises(AssertionError):
            check.geometry(corrupt, entry, donor, "q", mode, "bar")


if __name__ == "__main__":
    unittest.main()
