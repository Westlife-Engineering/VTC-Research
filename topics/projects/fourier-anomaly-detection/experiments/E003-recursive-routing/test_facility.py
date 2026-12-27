"""Synthetic CPU checks. No model, data, or worker imports."""

import json
import unittest

import numpy as np

import facility


def oracle(a, gram, arm, k):
    """Enumerate changes of the whole objective for small examples.

    At n=576 recompute every row from scratch, using two minima for all
    deletions or a dense matrix of candidate objectives for all insertions.
    No incremental gain, assignment or queue is shared with the kernel.
    """
    n = len(a)
    reverse = arm.startswith("reverse_")
    frozen = arm == "frozen_forward_a"
    own = "_own_" in arm
    cap = a.astype(np.float64) if arm.endswith("_a") else np.full(n, 2.)
    d = (np.float32(1) - np.clip(gram, -1, 1)).astype(np.float64)
    np.fill_diagonal(d, 0.)
    ids = np.arange(n)
    mask = np.full(n, reverse, dtype=bool)

    def nearest(chosen):
        return d[:, chosen].min(axis=1, initial=np.inf)

    def phi(chosen):
        return np.minimum(cap, nearest(chosen)).sum()

    start = phi(mask)
    decisions, costs, scores = [], [], []
    disagree = strict = 0
    initial = None
    for _ in range(n - k if reverse else k):
        avail = ids[mask if reverse else ~mask]
        previous = phi(mask)
        if n <= 32:
            change, self_cost = [], []
            for i in avail:
                trial = mask.copy()
                trial[i] = not reverse
                delta = phi(trial) - previous
                change.append(delta if reverse else -delta)
                if reverse:
                    self_cost.append(min(cap[i], d[i, trial].min()))
            change = np.array(change)
            self_cost = np.array(self_cost)
        elif reverse:
            tmp = np.minimum(d[:, avail], cap[:, None])
            best = tmp.argmin(axis=1)
            first = tmp[ids, best]
            tmp[ids, best] = np.inf
            change = np.bincount(best, tmp.min(axis=1) - first, minlength=len(avail))
            # Directly exclude the candidate from its own row, even with ties.
            same = d[np.ix_(avail, avail)]
            np.fill_diagonal(same, np.inf)
            self_cost = np.minimum(cap[avail], same.min(axis=1))
        else:
            u = np.minimum(nearest(mask), cap)
            change = previous - np.minimum(d[:, avail], u[:, None]).sum(axis=0)
        if reverse:
            disagree += int(self_cost.argmin() != change.argmin())
            strict += int(change[self_cost.argmin()] > change.min())
            selection = self_cost if own else change
            idx = selection.argmin()
        else:
            if initial is None:
                initial = change.copy()
            selection = initial[avail] if frozen else change
            idx = selection.argmax()
        mask[avail[idx]] = not reverse
        decisions.append(int(avail[idx]))
        costs.append(float(change[idx]))
        scores.append(float(selection[idx]))
    best = nearest(mask)
    strict_n = int(np.sum((a < best) & ~mask))
    order = ids[mask] if reverse else np.asarray(decisions)
    return order, dict(
        arm=arm, n=n, k=k, steps=decisions, costs=costs, scores=scores,
        phi_initial=float(start), phi_final=float(phi(mask)),
        own_disagreements=disagree if reverse else None,
        own_strict_disagreements=strict if reverse else None,
        cap_strict=strict_n, cap_equal=int(np.sum((a == best) & ~mask)),
        cap_n=n-k, cap_fraction=strict_n / (n-k) if k != n else None,
    )


class FacilityTest(unittest.TestCase):
    def check(self, a, gram, arm, k):
        order, trace = facility.select(a, gram, arm, k)
        expected, info = oracle(a, gram, arm, int(k))
        self.assertEqual(order.dtype, np.int64)
        np.testing.assert_array_equal(order, expected)
        self.assertEqual(trace, info)
        self.assertEqual(json.loads(json.dumps(trace, allow_nan=False)), trace)
        self.assertEqual(sum(trace["costs"]), abs(trace["phi_final"] - trace["phi_initial"]))
        self.assertTrue(all(x >= 0 for x in trace["costs"]))
        if arm == "forward_a" or arm == "forward_2" or arm.startswith("reverse_all_"):
            self.assertEqual(trace["costs"], trace["scores"])
        return order.tolist(), trace

    def test_small_exhaustive_oracle(self):
        rng = np.random.default_rng(101)
        for n in (1, 2, 5, 11, 17):
            # Asymmetric with ties, out-of-range similarities, nonunit diagonal.
            gram = rng.integers(-9, 10, (n, n)).astype(np.float32) / np.float32(8)
            a = rng.integers(0, 17, n).astype(np.float32) / np.float32(8)
            a, gram = a[::-1], gram[::-1, ::-1]
            a.flags.writeable = gram.flags.writeable = False
            for arm in facility.ARMS:
                for k in (1, np.int64((n + 1) // 2), n):
                    with self.subTest(n=n, k=k, arm=arm):
                        self.check(a, gram, arm, k)

    def test_removed_demand_changes_the_winner(self):
        a = np.full(3, 2, dtype=np.float32)
        g = np.array([[1, .75, 0], [.75, 1, .5], [0, .5, 1]], np.float32)
        # After 0 leaves, own costs tie. Deleting 1 would also cost .75 on row 0.
        for suffix in ("a", "2"):
            keep, all_t = self.check(a, g, "reverse_all_" + suffix, 1)
            other, own_t = self.check(a, g, "reverse_own_" + suffix, 1)
            self.assertEqual((keep, other), ([1], [2]))
            self.assertEqual(all_t["steps"], [0, 2])
            self.assertEqual(own_t["steps"], [0, 1])
            self.assertEqual(own_t["costs"], [.25, 1.25])
            self.assertEqual(own_t["scores"], [.25, .5])
            self.assertEqual(all_t["own_strict_disagreements"], 1)
        a[0] = .25
        self.assertEqual(self.check(a, g, "reverse_all_a", 1)[0], [2])

    def test_forward_without_forced_anchor_and_frozen_true_cost(self):
        a = np.array([.75, .75, 1], np.float32)
        g = np.array([[1, 1, 0], [1, 1, 0], [0, 0, 1]], np.float32)
        order, t = self.check(a, g, "forward_a", 2)
        frozen, f = self.check(a, g, "frozen_forward_a", 2)
        self.assertEqual(order, [0, 2])
        self.assertEqual(frozen, [0, 1])
        self.assertEqual(t["costs"], [1.5, 1.])
        self.assertEqual(f["scores"], [1.5, 1.5])
        self.assertEqual(f["costs"], [1.5, 0.])
        self.assertEqual(f["cap_equal"], 1)

    def test_fp32_rounding_then_double_sum(self):
        a = np.ones(3, np.float32)
        g = np.zeros((3, 3), np.float32)
        g[1, 2] = g[2, 1] = 2. ** -24
        self.assertEqual(self.check(a, g, "forward_a", 1)[0], [1])
        g[1, 2] = g[2, 1] = 2. ** -26
        self.assertEqual(self.check(a, g, "forward_a", 1)[0], [0])

    def test_full_scale_all_equal_including_zero_cap(self):
        a = np.zeros(576, np.float32)
        g = np.ones((576, 576), np.float32)
        for arm in facility.ARMS:
            order, trace = facility.select(a, g, arm)
            rev = arm.startswith("reverse_")
            self.assertEqual(trace["steps"], list(range(384 if rev else 192)))
            self.assertEqual(order.tolist(), list(range(384, 576) if rev else range(192)))
            self.assertEqual(trace["cap_equal"], 384)
            self.assertEqual(trace["phi_final"], 0.)
            self.assertEqual(sum(trace["costs"]), trace["phi_initial"])

    def test_full_scale_gram_and_cap_invariance(self):
        rng = np.random.default_rng(42)
        z = rng.normal(size=(615, 23)).astype(np.float32)
        z /= np.linalg.norm(z, axis=1, keepdims=True)
        gram = z[:576] @ z[:576].T
        a = np.float32(1) - np.clip(z[:576] @ z[576:].T, -1, 1).max(axis=1)
        for arm in facility.ARMS:
            with self.subTest(arm=arm):
                k = 192 if arm in ("reverse_all_a", "forward_a") else (
                    570 if arm.startswith("reverse_") else 6)
                order, trace = self.check(a, gram, arm, k)
                _, t = facility.select(a, gram, arm, k + (1 if arm.startswith("reverse_") else -1))
                self.assertEqual(trace["steps"][:-1], t["steps"])
                if arm.endswith("_2"):
                    # A can affect the counterfactual cap counts but never the decisions.
                    other, t = facility.select(np.zeros_like(a), gram, arm, k)
                    self.assertEqual(order, other.tolist())
                    self.assertEqual(trace["scores"], t["scores"])

    def test_invalid(self):
        a = np.ones(3, np.float32)
        g = np.eye(3, dtype=np.float32)
        for x, y in ((a[:, None], g), (a, g[:, 1:]), (a.astype(float), g),
                     (a, g.astype(float)), (a[:0], g[:0, :0]),
                     (np.ones(577, np.float32), np.eye(577, dtype=np.float32))):
            with self.assertRaises(ValueError):
                facility.select(x, y, "forward_a", 1)
        for v in (-np.inf, np.nan, np.inf, -.1, 2.1):
            with self.assertRaises(ValueError):
                facility.select(np.array([v, 0, 1], np.float32), g, "forward_2", 1)
        for v in (-np.inf, np.nan, np.inf):
            with self.assertRaises(ValueError):
                facility.select(a, np.full_like(g, v), "reverse_own_a", 1)
        for k in (0, 4, True, np.bool_(False), 1.5):
            with self.assertRaises((ValueError, TypeError)):
                facility.select(a, g, "forward_a", k)
        with self.assertRaises(ValueError):
            facility.select(a, g, "other", 1)


if __name__ == "__main__":
    unittest.main()
