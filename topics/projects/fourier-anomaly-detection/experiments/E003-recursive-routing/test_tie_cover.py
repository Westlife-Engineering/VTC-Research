"""D77 synthetic checks. Enumerate feasible rows from scratch at every step."""
from collections import Counter
from itertools import combinations
import json
import unittest

import numpy as np

import tie_cover as tc


def oracle(full, n, cells, budget, method):
    """No array histogram or inverse map. Count zero cells by direct set intersections."""
    queries = [set(map(int, r)) for r in full]
    votes = Counter(i for group in queries for i in group)
    quota = budget // n
    selected, available, left = set(), set(), []
    groups = []
    for donor in range(n):
        ref = list(range(donor*cells, (donor+1)*cells))
        cutoff = sorted((votes[i] for i in ref), reverse=True)[quota-1]
        strict = {i for i in ref if votes[i] > cutoff}
        tied = {i for i in ref if votes[i] == cutoff}
        selected |= strict
        available |= tied
        left.append(quota-len(strict))
        # Exact finite search over all constrained choices for this donor.
        best = max(sum(votes[i] for i in choice) for choice in combinations(ref, quota))
        groups.append(dict(donor=donor, cut=cutoff, strict=len(strict), tied=len(tied),
                           take=left[-1], retained=best))
    initial = [q for q in queries if q.isdisjoint(selected)]
    coverable = sum(bool(q & available) for q in initial)
    boundary, take = available.copy(), left.copy()
    steps, increments = [], []
    while len(selected) < budget:
        zero = [q for q in queries if q.isdisjoint(selected)]
        feasible = [i for i in available if left[i // cells]]
        gain = {i: sum(i in q for q in zero) for i in feasible}
        if method == "origin":
            winner = min(feasible)
        elif method == "reverse":
            winner = max(feasible)
        elif method == "rescue":
            winner = min(feasible, key=lambda i: (-gain[i], i))
        else:
            winner = min(feasible, key=lambda i: (gain[i], i))
        steps.append(winner)
        increments.append(gain[winner])
        available.remove(winner)
        left[winner // cells] -= 1
        selected.add(winner)
    h = Counter(len(selected & q) for q in queries)
    return dict(positions=sorted(selected), groups=groups, order=steps, gains=increments,
                initial_zero=len(initial), coverable_zero=coverable,
                boundary=boundary, take=take, hist=[h[i] for i in range(11)])


def cyclic(n, cells):
    return (np.arange(n*cells, dtype=np.int32)[:, None] + cells +
            np.arange(10, dtype=np.int32)) % (n*cells)


class TieCover(unittest.TestCase):
    def check(self, full, n, cells, budget):
        original = full.copy()
        ids = [f"support-{i}" for i in range(n)]
        out = tc.choose(full, ids, cells, budget)
        self.assertEqual(tuple(out), ("origin", "reverse", "rescue", "redundant"))
        votes = np.bincount(full.ravel(), minlength=len(full))
        for method, plan in out.items():
            ref = oracle(full, n, cells, budget, method)
            pos, d = plan["positions"], plan["diagnostic"]
            self.assertEqual(pos.dtype, np.int64)
            self.assertEqual(pos.tolist(), ref["positions"])
            self.assertEqual(d["groups"], ref["groups"])
            self.assertEqual(d["initial_zero"], ref["initial_zero"])
            self.assertEqual(d["coverable_zero"], ref["coverable_zero"])
            self.assertEqual(d["unavoidable_zero"], ref["initial_zero"] - ref["coverable_zero"])
            self.assertEqual(d["covered_zero"], sum(ref["gains"]))
            self.assertEqual(d["none_ten"], ref["hist"][0])
            self.assertEqual(d["all_ten"], ref["hist"][10])
            self.assertEqual(d["hist"], ref["hist"])
            self.assertEqual(d["retained"], sum(i*h for i, h in enumerate(ref["hist"])))
            self.assertEqual(d["slots"], n*cells*10)
            self.assertEqual(d["boundary_ambiguous"], sum(r["tied"] > r["take"] for r in d["groups"]))
            self.assertEqual(d["changed_vs_origin"], len(set(out["origin"]["positions"]) - set(pos)))
            self.assertEqual(d["max_changed"], out["reverse"]["diagnostic"]["changed_vs_origin"])
            self.assertEqual(d["retained"], out["origin"]["diagnostic"]["retained"])
            json.dumps(d, allow_nan=False)
            if method in ("rescue", "redundant"):
                boundary = np.isin(np.arange(len(full)), list(ref["boundary"]))
                strict = np.isin(np.arange(len(full)), list(set(pos)-ref["boundary"]))
                zero = ~strict[full].any(axis=1)
                order, gain = tc._greedy(full, boundary, np.array(ref["take"]), zero,
                                         tc._graph(full, votes), method == "rescue")
                self.assertEqual(order.tolist(), ref["order"])
                self.assertEqual(gain.tolist(), ref["gains"])
        np.testing.assert_array_equal(full, original)
        return out

    def test_global_ties_and_repeated_decrements(self):
        full = cyclic(4, 6)
        out = self.check(full, 4, 6, 4)
        self.assertEqual(out["origin"]["positions"].tolist(), [0, 6, 12, 18])
        self.assertEqual(out["reverse"]["positions"].tolist(), [5, 11, 17, 23])
        self.assertEqual(out["rescue"]["diagnostic"]["initial_zero"], 24)
        self.assertEqual(out["rescue"]["diagnostic"]["coverable_zero"], 24)
        self.assertEqual(out["rescue"]["diagnostic"]["none_ten"], 0)
        self.assertGreater(out["redundant"]["diagnostic"]["none_ten"], 0)
        self.assertEqual(oracle(full, 4, 6, 4, "rescue")["order"][:2], [0, 10])
        self.assertEqual(oracle(full, 4, 6, 4, "redundant")["order"][:2], [0, 23])

    def test_noncontiguous_and_mixed_boundaries(self):
        rng = np.random.default_rng(42)
        for n, cells in ((3, 7), (4, 5), (5, 6)):
            ids = np.arange(n*cells)
            for _ in range(5):
                matrix = np.zeros((len(ids), 17), dtype=np.int32)
                for i in ids:
                    valid = ids[ids//cells != i//cells]
                    matrix[i, :10] = rng.choice(valid, size=10, replace=False)
                matrix.flags.writeable = False
                for quota in (1, 2, cells-1):
                    with self.subTest(n=n, cells=cells, quota=quota):
                        self.check(matrix[:, :10], n, cells, n*quota)

    def test_forced_groups_and_zero_vote_fill(self):
        # Each query has the first five rows of each other donor. The last
        # two rows of each donor have no votes, with only one remaining seat.
        full = np.array([[j*7+k for j in range(3) if i//7 != j for k in range(5)]
                         for i in range(21)], dtype=np.int32)
        plans = self.check(full, 3, 7, 18)
        d = plans["rescue"]["diagnostic"]
        self.assertEqual((d["initial_zero"], d["boundary_rows"], d["max_changed"]), (0, 6, 3))
        for mode in ("rescue", "redundant"):
            np.testing.assert_array_equal(plans[mode]["positions"], plans["origin"]["positions"])
        all_rows = self.check(full, 3, 7, 21)
        for plan in all_rows.values():
            self.assertEqual(plan["diagnostic"]["max_changed"], 0)
            self.assertEqual(plan["diagnostic"]["all_ten"], 21)

    def test_invalid(self):
        full = cyclic(4, 6)
        ids = list("abcd")
        for bad in (full.astype(np.int64), full[:, :-1], full[:-1], -full):
            with self.assertRaises(ValueError):
                tc.choose(bad, ids, 6, 4)
        for invalid in (0, 5, 24, full[0, 2]):
            bad = full.copy()
            bad[0, 0] = invalid
            with self.assertRaises(ValueError):
                tc.choose(bad, ids, 6, 4)
        for bad in (0, 5, 28, True, 4.5):
            with self.assertRaises((ValueError, TypeError)):
                tc.choose(full, ids, 6, bad)
        with self.assertRaises(ValueError):
            tc.choose(full, list("abbc"), 6, 4)


if __name__ == "__main__":
    unittest.main()
