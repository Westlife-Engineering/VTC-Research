"""R33 synthetic checks and independent per-image NumPy audit for smoke runs."""

import json
import unittest

import numpy as np

import joint
import surplus


MODES = ("minus", "plus", "diverse", "frozen_minus", "frozen_plus", "least")


def _check_minus(k, info):
    """For dynamic minus, nonpositive winners must form the entire suffix."""
    start = info["first_d_le_a"]
    assert info["negative"] == info["d_lt_a"] <= info["d_le_a"]
    assert info["d_le_a"] == info["score_d_le_a"]
    if start is None:
        assert info["d_le_a"] == 0
    else:
        assert 2 <= start <= k and info["d_le_a"] == k - start + 1
        assert info["remaining_d_gt_a"] == 0 and info["last_score"] <= 0


def oracle(a, gram, k, mode):
    """Recompute the nearest distance from the full selected prefix at each step."""
    assert mode in MODES and 1 <= k <= len(a)
    order = [int(np.argmax(a))]
    distance = np.float32(1) - np.clip(gram, -1, 1)
    available = np.ones(len(a), dtype=bool)
    available[order] = False
    frozen = mode.startswith("frozen_")
    scores, le_steps = [], []
    lt = used_le = 0
    while len(order) < k:
        ids = np.flatnonzero(available)
        actual = distance[order].min(axis=0)[ids]
        used = distance[order[0], ids] if frozen else actual
        x = a[ids]
        if mode in ("minus", "frozen_minus"):
            score = used - x
        elif mode in ("plus", "frozen_plus"):
            score = used + x
        elif mode == "least":
            score = x
        else:
            score = used
        win = int(score.argmin() if mode == "least" else score.argmax())
        if mode == "minus" and le_steps:
            assert (actual <= x).all()
        chosen = int(ids[win])
        order.append(chosen)
        available[chosen] = False
        scores.append(float(score[win]))
        if actual[win] <= x[win]:
            le_steps.append(len(order))
        lt += int(actual[win] < x[win])
        if mode != "least":
            used_le += int(used[win] <= x[win])
    final = distance[order].min(axis=0)
    info = dict(steps=1 if mode == "least" else min(2, k) if frozen else int(k),
                updated=not frozen and mode != "least", first_score=float(a[order[0]]),
                last_score=scores[-1] if scores else None,
                negative=sum(value < 0 for value in scores), d_lt_a=lt, d_le_a=len(le_steps),
                first_d_le_a=le_steps[0] if le_steps else None,
                remaining_d_gt_a=int(np.count_nonzero(available & (final > a))),
                score_d_le_a=None if mode == "least" else used_le)
    if mode == "minus":
        _check_minus(k, info)
        assert all(x >= y for x, y in zip(scores, scores[1:]))
    return np.asarray(order, dtype=np.int64), info


def verify(a, gram, k, mode, order, info):
    """Check one inspect=True result using supplied tensors only. No file access."""
    reference, stats = oracle(a, gram, k, mode)
    actual = np.asarray(order)
    assert actual.dtype.kind in "iu" and actual.shape == (k,)
    np.testing.assert_array_equal(actual, reference)
    if mode == "minus":
        _check_minus(k, info)
    assert info == stats, (mode, info, stats)
    return True


class SurplusTest(unittest.TestCase):
    def check(self, a, g, k, mode):
        order, info = surplus.select(a, g, k, mode, inspect=True)
        self.assertEqual(order.dtype, np.int64)
        self.assertEqual(len(set(order)), k)
        self.assertTrue(verify(a, g, k, mode, order, info))
        json.dumps(info, allow_nan=False)
        plain, short = surplus.select(a, g, k, mode)
        np.testing.assert_array_equal(plain, order)
        self.assertEqual(short, dict(steps=info["steps"], updated=info["updated"]))
        return order, info

    def test_real_size_and_r12(self):
        for seed in (42, 314159):
            rng = np.random.default_rng(seed)
            z = rng.normal(size=(576 + 21, 32)).astype(np.float32)
            z /= np.linalg.norm(z, axis=1, keepdims=True)
            g = z[:576] @ z[:576].T
            a = np.float32(1) - np.clip((z[:576] @ z[576:].T).max(1), -1, 1)
            a.flags.writeable = g.flags.writeable = False
            for k in (np.int64(72), 192):
                orders = {mode: self.check(a, g, k, mode)[0] for mode in MODES}
                for name in ("minus", "plus"):
                    np.testing.assert_array_equal(orders[name][:2], orders["frozen_" + name][:2])
                expected = joint.select(a, g, k, "diverse")[0]
                np.testing.assert_array_equal(orders["diverse"], expected)
                if k == 72:
                    short = orders
                else:
                    for mode in MODES:
                        np.testing.assert_array_equal(orders[mode][:72], short[mode])
        self.assertEqual(surplus.native()._name, str(surplus.SO))

    def test_freeze_decouples_selection_from_true_distance(self):
        a = np.array([2, .5, .5, .5, .5], np.float32)
        g = np.eye(5, dtype=np.float32)
        g[0, 1:] = g[1:, 0] = [-.25, .125, .25, .625]
        g[1, 2] = g[2, 1] = .9375
        for mode in ("minus", "plus"):
            live, _ = self.check(a, g, 3, mode)
            fixed, counts = self.check(a, g, 3, "frozen_" + mode)
            self.assertEqual(live.tolist(), [0, 1, 3])
            self.assertEqual(fixed.tolist(), [0, 1, 2])
            self.assertEqual(counts["score_d_le_a"], 0)
            self.assertEqual(counts["first_d_le_a"], 3)
            self.assertEqual(counts["remaining_d_gt_a"], 1)
            self.assertEqual((counts["negative"], counts["d_lt_a"]), (0, 1))
        _, counts = self.check(a, g, 4, "frozen_minus")
        self.assertEqual((counts["first_d_le_a"], counts["d_le_a"]), (3, 1))

    def test_nonpositive_suffix_and_corrupted_witness(self):
        a = np.array([2, 1, 1, 1, 1], np.float32)
        g = np.eye(5, dtype=np.float32)
        g[0, 1:] = g[1:, 0] = [-.5, 0, .25, .75]
        order, stats = self.check(a, g, 4, "minus")
        self.assertEqual(order.tolist(), [0, 1, 2, 3])
        self.assertEqual((stats["first_d_le_a"], stats["d_le_a"], stats["negative"]), (3, 2, 1))
        self.assertEqual(stats["remaining_d_gt_a"], 0)
        self.assertTrue(verify(a, g, 4, "minus", order.tolist(), stats))
        for bad in (dict(stats, remaining_d_gt_a=1),
                    dict(stats, d_le_a=1, score_d_le_a=1, last_score=.25)):
            with self.assertRaises(AssertionError):
                _check_minus(4, bad)
            with self.assertRaises(AssertionError):
                verify(a, g, 4, "minus", order, bad)
        with self.assertRaises(AssertionError):
            verify(a, g, 4, "minus", order[::-1], stats)

    def test_all_negative_ties_and_single_seed(self):
        for n in (1, 2, 11):
            a = np.full(n, 2, np.float32)
            g = np.ones((n, n), np.float32)
            for mode in MODES:
                _, info = self.check(a, g, 1, mode)
                self.assertIsNone(info["first_d_le_a"])
                self.assertIsNone(info["last_score"])
                order, info = self.check(a, g, n, mode)
                self.assertEqual(order.tolist(), list(range(n)))
                self.assertEqual(info["negative"], n - 1 if mode.endswith("minus") else 0)
                self.assertEqual(info["remaining_d_gt_a"], 0)
        # The final diagnostic must incorporate the last center even with k=1.
        a = np.array([0, .5, .25], np.float32)
        g = np.eye(3, dtype=np.float32)
        for mode in MODES:
            order, info = self.check(a, g, 1, mode)
            self.assertEqual((order.tolist(), info["remaining_d_gt_a"]), ([1], 2))

    def test_lowest_and_fp32_ties(self):
        a = np.array([.5, .5, .25, 2, 2, .25], np.float32)
        least, _ = self.check(a, np.eye(6, dtype=np.float32), 6, "least")
        self.assertEqual(least.tolist(), [3, 2, 5, 0, 1, 4])
        g = np.eye(3, dtype=np.float32)
        for mode, values in (("plus", [2, 0, 2**-25]), ("minus", [2, 2**-26, 0])):
            for prefix in ("", "frozen_"):
                order, _ = self.check(np.array(values, np.float32), g, 3, prefix + mode)
                self.assertEqual(order.tolist(), [0, 1, 2])
        g[0, 1:] = g[1:, 0] = [1.01, -1.01]
        order, stats = self.check(np.array([2, 0, 0], np.float32), g, 2, "diverse")
        self.assertEqual((order.tolist(), stats["last_score"]), ([0, 2], 2.))

    def test_strided_discrete_ties_every_budget(self):
        rng = np.random.default_rng(76)
        for n in (3, 9, 17):
            a = (rng.integers(0, 9, n).astype(np.float32) / 4)[::-1]
            g = (rng.integers(-5, 6, (n, n)).astype(np.float32) / 4)[::-1, ::-1]
            a.flags.writeable = g.flags.writeable = False
            for mode in MODES:
                for k in range(1, n + 1):
                    self.check(a, g, k, mode)

    def test_reject(self):
        a = np.ones(4, np.float32)
        g = np.eye(4, dtype=np.float32)
        for x, y in ((a[:, None], g), (a, g.ravel()), (a, g[:, :-1]),
                     (a.astype(float), g), (a, g.astype(float)),
                     (a[:0], g[:0, :0]), (np.zeros(577, np.float32), np.eye(577, dtype=np.float32))):
            with self.assertRaises(ValueError):
                surplus.select(x, y, 1, "minus")
        for val in (-.01, 2.01, np.nan, np.inf, -np.inf):
            x = a.copy()
            x[-1] = val
            with self.assertRaises(ValueError):
                surplus.select(x, g, 1, "least")
        for val in (np.nan, np.inf, -np.inf):
            y = g.copy()
            y[-1, -1] = val
            with self.assertRaises(ValueError):
                surplus.select(a, y, 1, "least")
        for k in (-1, 0, 5, 1.2, True, np.bool_(False)):
            with self.assertRaises((ValueError, TypeError)):
                surplus.select(a, g, k, "plus")
        with self.assertRaises(ValueError):
            surplus.select(a, g, 2, "unknown")
        with self.assertRaises(ValueError):
            surplus.select(a, g, 2, "minus", inspect=1)
        with self.assertRaises(TypeError):
            surplus.select(a, g, 2, "minus", True)


if __name__ == "__main__":
    unittest.main()
