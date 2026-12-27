"""In-memory R111 checks. The small assignment oracle includes crossing permutations."""
from itertools import permutations
import json
import unittest

import numpy as np

import swap_matched as sm


def squared(*lengths):
    d2 = np.zeros(576, np.float64)
    d2[:len(lengths)] = np.square(np.asarray(lengths, np.float64))
    return d2


def exhaustive(lengths, selected, target, exclusive):
    valid = set(selected) & set(exclusive)
    key = lambda i: (lengths[i], i)
    hits = sorted(valid & set(target), key=key)
    pool = valid - set(target)
    # All injections, then noncrossing, then earliest last pair on ties.
    candidates = []
    for p in permutations(pool, len(hits)):
        order = tuple(map(key, p))
        crossing = order != tuple(sorted(order))
        loss = sum((lengths[i]-lengths[j])**2 for i, j in zip(hits, p, strict=True))
        candidates.append((loss, crossing, order[::-1], p))
    best, crossing, _, controls = min(candidates)
    assert not crossing
    return best, [[i, j] for i, j in zip(hits, controls, strict=True)]


class SwapMatched(unittest.TestCase):
    def test_feature_path_and_cost_reuse(self):
        q = np.zeros((576, 3584), np.float32)
        d = np.zeros_like(q)
        q[0, :2] = [3, -4]
        d[1, -1] = -5
        q[32, 7], d[32, 7] = 2, 1
        q[575, 3], d[575, 3] = 2.**100, -(2.**100)
        q.flags.writeable = d.flags.writeable = False
        want = squared(5, 5)
        want[32], want[575] = 1., 2.**202
        costs = sm.cost(q, d)
        self.assertEqual(costs.dtype, np.float64)
        np.testing.assert_array_equal(costs, want)
        np.testing.assert_array_equal(sm.cost(d[:, ::-1], q[:, ::-1]), want)
        ids = [0, 1, 32]
        got = sm.choose(q, d, ids, [0])
        self.assertEqual(got, sm.choose_cost(costs, ids, [0]))
        self.assertEqual(got, sm.single(q, d, ids, [0], {0: .25}))
        self.assertEqual(got["pairs"], [[0, 1]])
        self.assertEqual(got["mismatch_sq"], 0.)
        json.dumps(got, allow_nan=False)

    def test_global_and_norm_objective(self):
        # Greedy nearest gives (4,5) then (6,1), with cost 26 instead of 10.
        d2 = squared(6, 4, 5, 20, 1)
        got = sm.choose_cost(d2, range(5), [0, 1])
        self.assertEqual(got, dict(status="ok", allowed_n=5, hit_n=2, pool_n=3,
                                   treated=[0, 1], control=[2, 4], pairs=[[1, 4], [0, 2]],
                                   treated_sq=52., control_sq=26., mismatch_sq=10., max_gap=3.))
        # Squared-energy matching would prefer 2 over 7. L2 matching prefers 7.
        self.assertEqual(sm.choose_cost(squared(5, 2, 7), [0, 1, 2], [0])["control"], [2])
        self.assertEqual(sm.choose_cost(squared(5, 7, 3), [0, 1, 2], [0])["control"], [2])

    def test_exhaustive_small_and_permutations(self):
        rng = np.random.default_rng(111)
        for n in range(2, 10):
            for h in range(1, n//2+1):
                for _ in range(6):
                    lengths = rng.integers(0, 8, size=n+2).tolist()
                    order = rng.permutation(n+2).tolist()
                    # One selected row excluded, one exclusive row not selected.
                    ids = sorted(order[:-1])
                    exclusive = order[:n]+[order[-1]]
                    target = order[:h]+order[n:]
                    loss, pairs = exhaustive(lengths, ids, target, exclusive)
                    d2 = squared(*lengths)
                    got = sm.choose_cost(d2, ids, target, exclusive=exclusive)
                    self.assertEqual((got["mismatch_sq"], got["pairs"]), (loss, pairs))
                    self.assertEqual(got["control"], sorted(j for _, j in pairs))
                    self.assertEqual(got, sm.choose_cost(d2, np.array(ids), target[::-1],
                                                        exclusive=set(exclusive)))
                    json.dumps(got, allow_nan=False)

    def test_full_and_boundaries(self):
        d2 = squared()
        for m in (1, 192, 288):
            info = sm.choose_cost(d2, range(576), range(576-m, 576))
            self.assertEqual(info["pairs"], [[576-m+i, i] for i in range(m)])
        for ids, target, exc, status in (
                ([0, 1], [0], {2}, "empty_allowed"),
                ([0, 1], [0], {1}, "no_hit"),
                ([0, 1], [], None, "no_hit"),
                ([0, 1], [1], {1}, "insufficient_controls"),
                (range(576), range(289), None, "insufficient_controls")):
            info = sm.choose_cost(d2, ids, target, exclusive=exc)
            self.assertEqual(info["status"], status)
            self.assertEqual(info["control"], [])
            self.assertEqual(info["pairs"], [])
            self.assertEqual(info["hit_n"], len(info["treated"]))
            for k in ("mismatch_sq", "control_sq", "max_gap"):
                self.assertIsNone(info[k])
            json.dumps(info, allow_nan=False)

    def test_single_restrict_before_max_and_exclude_all_target(self):
        w = {0: 1., 1: .5, 2: .5}
        area = np.zeros(576)
        area[:3] = [1., .5, .5]
        d2 = squared(1, 4, 4, 9)
        got = sm.single_cost(d2, range(4), [2, 1, 0], w, exclusive=[3, 2, 1])
        self.assertEqual(got, sm.single_cost(d2, [1, 2, 3], [0, 1, 2], area))
        self.assertEqual(got["pairs"], [[1, 3]])
        self.assertEqual((got["hit_n"], got["pool_n"], got["mismatch_sq"]), (2, 1, 25.))
        self.assertEqual(sm.choose_cost(d2, [1, 2, 3], list(w))["status"], "insufficient_controls")

    def test_rejection(self):
        q = np.zeros((576, 3584), np.float32)
        for other in (q[:-1], q[:, 1:], q.view(np.int32)):
            with self.assertRaises(ValueError):
                sm.cost(q, other)
        for bad in (np.inf, np.nan, np.float32(1.00001)):
            q[0, 0] = bad
            with self.assertRaises(ValueError):
                sm.cost(q, q)
        d2 = squared()
        for bad in (d2[:-1], d2.astype(np.float32), d2-1, np.full(576, np.inf), np.full(576, np.nan)):
            with self.assertRaises(ValueError):
                sm.choose_cost(bad, [0, 1], [0])
        for ids in ([1, 0], [0, 0], [0, -1], [0, 576], [0, True], [0, 2.0], {0, 1}):
            with self.assertRaises(ValueError):
                sm.choose_cost(d2, ids, [0])
        for ids in ([0, 0], [-1], [576], [False]):
            with self.assertRaises(ValueError):
                sm.choose_cost(d2, [0, 1], ids)
            with self.assertRaises(ValueError):
                sm.choose_cost(d2, [0, 1], [0], exclusive=ids)
        for w in (None, {}, {0: 0}, {0: np.nan}, {1: 1}, {0: True}, [1.], np.ones(576)):
            with self.assertRaises(ValueError):
                sm.single_cost(d2, [0, 1], [0], w)


if __name__ == "__main__":
    unittest.main()
