"""Synthetic R104 witnesses. No features, models or execution artifacts required."""
from itertools import product
import unittest

import numpy as np

import partition_core as pc


def distances(v):
    return np.stack([np.sum((v[:, i]-v[:, j])**2, axis=-1) for i in range(3)
                     for j in range(i+1, 4)], axis=1).astype(np.float32)


def strings():
    # Quotient all labelled assignments by label renaming, independently of RGS generation.
    out = set()
    for raw in product(range(4), repeat=4):
        first = list(dict.fromkeys(raw))
        out.add(tuple(first.index(x) for x in raw))
    return sorted(out)


def direct(v, s):
    # Coordinate-space criterion. Use integer vectors here so that the scaled
    # exact SSE is integral, even when the mean of a triple contains thirds.
    loss = 0.
    for j in set(s):
        values = v[np.array(s) == j]
        loss += np.square(values-values.mean(0)).sum()
    return int(round(12*loss))


def unit_rows(n=144, seed=104):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, 4, 13))
    return x/np.linalg.norm(x, axis=2, keepdims=True)


class Partition(unittest.TestCase):
    def test_geometry_and_all_local_optima(self):
        self.assertEqual(pc.PAIRS, ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)))
        y, x = np.indices((24, 24))
        np.testing.assert_array_equal((y//2*12+x//2).ravel()[pc.CELLS],
                                      np.repeat(np.arange(144)[:, None], 4, 1))
        np.testing.assert_array_equal((y%2*2+x%2).ravel()[pc.CELLS],
                                      np.tile(np.arange(4), (144, 1)))
        np.testing.assert_array_equal(np.sort(pc.CELLS.ravel()), np.arange(576))
        directions = np.r_[np.eye(2), -np.eye(2)]
        v = directions[np.asarray(list(product(range(4), repeat=4)))]
        part = strings()
        self.assertEqual(len(part), 15)
        opt = pc.local(distances(v))
        for i, a in enumerate(v):
            scores = [(direct(a, s), s) for s in part]
            for j in range(4):
                best, s = min(p for p in scores if max(p[1]) == j)
                self.assertEqual(tuple(opt.labels[i, j]), s)
                self.assertEqual(opt.cost12[i, j], best)
                self.assertEqual(opt.losses[i, j], best/12.)

    def test_full_enumeration_and_dp_tie(self):
        # All 15^3 joint partitions, including ties in allocation and local optima.
        v = np.eye(4)[np.array([[0, 0, 1, 1], [0, 1, 2, 3], [1, 2, 2, 3]])]
        opt = pc.local(distances(v))
        part = strings()
        losses = [{s: direct(a, s) for s in part} for a in v]
        oracle = {}
        for s in product(part, repeat=3):
            c = tuple(len(set(z)) for z in s)
            value = sum(losses[i][z] for i, z in enumerate(s))
            proposal = value, c[::-1], s
            oracle[sum(c)] = min(oracle.get(sum(c), proposal), proposal)
        for k in range(3, 13):
            c = pc.allocate(opt.cost12, k)
            seq = tuple(tuple(t) for t in opt.labels[np.arange(3), c-1])
            self.assertEqual((opt.cost12[np.arange(3), c-1].sum(), tuple(c[::-1]), seq), oracle[k])
        rng = np.random.default_rng(20)
        for cost in (np.zeros((5, 4)), rng.integers(0, 6, (5, 4)).astype(float)):
            for k in range(5, 21):
                _, want = min((sum(cost[i, j-1] for i, j in enumerate(c)), c[::-1])
                              for c in product(range(1, 5), repeat=5) if sum(c) == k)
                self.assertEqual(tuple(pc.allocate(cost, k)), want[::-1])

    def check_plan(self, d, plan, k):
        self.assertEqual(plan.counts.shape, (144,))
        self.assertEqual(plan.labels.shape, (144, 4))
        self.assertEqual(plan.cluster.shape, (576,))
        self.assertEqual(plan.anchors.shape, (k,))
        self.assertEqual(plan.members.shape, (k, 4))
        self.assertEqual(plan.sizes.shape, (k,))
        for a in plan[:6]:
            self.assertEqual(a.dtype, np.int64)
        self.assertTrue(np.all(np.diff(plan.anchors) > 0))
        np.testing.assert_array_equal(plan.cluster[plan.anchors], np.arange(k))
        np.testing.assert_array_equal(plan.sizes, np.bincount(plan.cluster, minlength=k))
        np.testing.assert_array_equal(np.sort(plan.members[plan.members >= 0]), np.arange(576))
        self.assertEqual(plan.counts.sum(), k)
        self.assertEqual(plan.losses.dtype, np.float64)
        d = d.astype(np.float64)
        total = 0.
        for b, cells in enumerate(pc.CELLS):
            matrix = np.zeros((4, 4))
            matrix[np.triu_indices(4, 1)] = d[b]
            matrix = matrix+matrix.T
            labels = plan.labels[b].tolist()
            self.assertEqual(list(dict.fromkeys(labels)), list(range(plan.counts[b])))
            cost = 0.
            for j in range(plan.counts[b]):
                ii = np.flatnonzero(plan.labels[b] == j)
                ids = cells[ii]
                z = plan.cluster[ids[0]]
                self.assertTrue((plan.cluster[ids] == z).all())
                self.assertEqual(plan.sizes[z], len(ids))
                self.assertEqual(plan.members[z].tolist(), ids.tolist()+[-1]*(4-len(ids)))
                dist = matrix[np.ix_(ii, ii)]
                self.assertEqual(plan.anchors[z], ids[dist.sum(1).argmin()])
                cost += (12//len(ids))*dist.sum()/2
            self.assertEqual(plan.losses[b], cost/12)
            total += cost
        self.assertEqual(plan.loss, total/12)

    def assert_plan_equal(self, a, b):
        for x, y in zip(a, b, strict=True):
            np.testing.assert_array_equal(x, y)

    def test_allocations_and_replay(self):
        d = distances(unit_rows())
        d.flags.writeable = False
        plans = pc.solve(d)
        self.assertEqual(tuple(plans), pc.MODES)
        dp = plans["dp"]
        for mode, plan in plans.items():
            self.check_plan(d, plan, 192)
            self.assert_plan_equal(plan, pc.select(d, mode))
            self.assert_plan_equal(plan, pc.given(d, plan.counts.tolist()))
            self.assertGreaterEqual(plan.loss, dp.loss)
        for b in range(144):
            r, c = divmod(b, 12)
            self.assertEqual(plans["shift"].counts[b], dp.counts[12*r+(c+6) % 12])
            self.assertEqual(plans["uniform"].counts[b], 1+int((r+c) % 3 == 0))
        cost = pc.local(d).cost12
        chosen = sorted(range(144), key=lambda b: (cost[b, 1]-cost[b, 0], b))[:48]
        np.testing.assert_array_equal(np.flatnonzero(plans["gain"].counts == 2), sorted(chosen))
        self.assertLessEqual(plans["gain"].loss, plans["uniform"].loss)

    def test_zero_ties_and_gain_counterexample(self):
        d = np.zeros((144, 6), np.float32)
        p = pc.solve(d)
        self.assertEqual(p["dp"].counts.tolist(), [4]*16+[1]*128)
        self.assertEqual(p["gain"].counts.tolist(), [2]*48+[1]*96)
        c = np.tile([1, 2, 3, 4], 36)
        fixed = pc.given(d, c)
        self.check_plan(d, fixed, 360)
        self.assertEqual(fixed.labels[:4].tolist(),
                         [[0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 2], [0, 1, 2, 3]])
        # Four mutually orthogonal directions in each of 16 blocks. The best
        # binary upgrade leaves two units of SSE there, whereas DP can spend 3 extras.
        d[:16] = 2.
        p = pc.solve(d)
        self.assertEqual(p["dp"].loss, 0.)
        self.assertEqual(p["gain"].loss, 32.)
        self.assertGreater(p["shift"].loss, 0.)

    def test_medoid_order_and_extremes(self):
        v = np.eye(3)[np.zeros((144, 4), dtype=int)]
        v[0] = np.eye(3)[[0, 1, 2, 2]]
        d = distances(v)
        p = pc.select(d, k=144)
        self.assertEqual(p.anchors[:2].tolist(), [2, 4])
        self.assertEqual(p.anchors[p.cluster[0]], 24)
        self.check_plan(d, p, 144)
        for k in (145, 191, 193, 288, 575, 576):
            p = pc.select(d, k=k)
            self.check_plan(d, p, k)
        np.testing.assert_array_equal(p.anchors, np.arange(576))
        np.testing.assert_array_equal(p.cluster, np.arange(576))
        self.assertEqual(pc.select(d, "gain", 288).counts.tolist(), [2]*144)

    def test_rejects(self):
        d = np.zeros((144, 6), np.float32)
        for bad in (d.T, d[:-1], d.astype(float), d[:, :-1], d-1,
                    np.full_like(d, np.nan), np.full_like(d, np.inf)):
            with self.assertRaises(ValueError):
                pc.select(bad)
        for c in (np.zeros(144, int), np.full(144, 5), np.ones(145, int),
                  np.ones(144), np.ones(144, bool)):
            with self.assertRaises(ValueError):
                pc.given(d, c)
        for k in (143, 577, 192., True):
            with self.assertRaises(ValueError):
                pc.select(d, k=k)
        for mode, k in (("invalid", 192), ("uniform", 144), ("gain", 289)):
            with self.assertRaises(ValueError):
                pc.select(d, mode, k)
        for modes in ((), ("gain", "gain")):
            with self.assertRaises(ValueError):
                pc.solve(d, modes=modes)
        for cost in (d, np.empty((0, 4)), np.full((3, 4), np.inf), np.ones((4, 3))):
            with self.assertRaises(ValueError):
                pc.allocate(cost, 6)


if __name__ == "__main__":
    unittest.main()
