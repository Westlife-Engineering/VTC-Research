"""R12 synthetic CPU checks against a whole-prefix NumPy implementation."""

import json
import unittest

import numpy as np

import joint


N = 576
MODES = ("joint", "frozen", "diverse")


def oracle(a, gram, k, mode):
    """Recompute the entire candidate set and its nearest distance at each step."""
    order = [int(np.argmax(a))]
    distance = np.float32(1) - np.clip(gram, -1, 1)
    scores, comparisons = [], []
    while len(order) < k:
        prefix = order[:1] if mode == "frozen" else order
        available = np.ones(N, dtype=bool)
        available[order] = False
        ids = np.flatnonzero(available)
        d = distance[prefix].min(axis=0)[ids]
        x = a[ids]
        s = d if mode == "diverse" else np.minimum(x, d)
        idx = int(np.argmax(s))
        order.append(int(ids[idx]))
        scores.append(float(s[idx]))
        comparisons.append(int(x[idx] > d[idx]) - int(x[idx] < d[idx]))
    info = dict(a_lt_d=comparisons.count(-1), a_eq_d=comparisons.count(0),
                a_gt_d=comparisons.count(1), first_score=float(a[order[0]]),
                last_score=scores[-1] if scores else None,
                nonincreasing=all(b <= a for a, b in zip(scores, scores[1:])))
    return np.array(order, dtype=np.int64), info


class JointTest(unittest.TestCase):
    def check(self, a, gram, k, mode):
        expected, info = oracle(a, gram, k, mode)
        actual, got = joint.select(a, gram, k, mode, inspect=True)
        self.assertEqual(actual.dtype, np.int64)
        self.assertEqual(len(set(actual)), k)
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(got, info)
        self.assertEqual(got["a_lt_d"] + got["a_eq_d"] + got["a_gt_d"], k - 1)
        self.assertTrue(got["nonincreasing"])
        json.dumps(got, allow_nan=False)
        plain, empty = joint.select(a, gram, k, mode)
        self.assertEqual(empty, {})
        np.testing.assert_array_equal(plain, actual)
        return actual, got

    def test_normalized_rows_and_budgets(self):
        for seed in (42, 314159):
            rng = np.random.default_rng(seed)
            z = rng.normal(size=(N + 83, 64)).astype(np.float32)
            z /= np.linalg.norm(z, axis=1, keepdims=True)
            query, normal = z[:N], z[N:]
            gram = query @ query.T
            similarities = query @ normal.T
            a = np.float32(1) - np.clip(similarities.max(1), -1, 1)
            a.flags.writeable = gram.flags.writeable = False
            orders = {}
            for mode in MODES:
                order, _ = self.check(a, gram, 192, mode)
                short, _ = self.check(a, gram, np.int64(72), mode)
                np.testing.assert_array_equal(order[:72], short)
                orders[mode] = order
            np.testing.assert_array_equal(orders["joint"][:2], orders["frozen"][:2])
            # Independently concatenate support and chosen similarity columns.
            for t in (1, 2, 17, 71, 191):
                chosen = orders["joint"][:t]
                union = np.column_stack((similarities, gram[chosen].T))
                score = np.float32(1) - np.clip(union, -1, 1).max(axis=1)
                score[chosen] = -1
                self.assertEqual(int(score.argmax()), orders["joint"][t])

    def test_new_and_previous_neighbors(self):
        a = np.zeros(N, dtype=np.float32)
        a[:7] = [2, 1.5, 1.25, 1, .75, .5, .0625]
        g = np.eye(N, dtype=np.float32)
        g[0, 1:7] = g[1:7, 0] = [0, .125, .25, .875, .5, -.5]
        g[1, 2] = g[2, 1] = .875
        g[1, 4] = g[4, 1] = -.5
        # Cell 2 becomes redundant after 1. Cell 4 must remember its proximity to 0.
        updated, info = self.check(a, g, 7, "joint")
        frozen, _ = self.check(a, g, 7, "frozen")
        diverse, _ = self.check(a, g, 7, "diverse")
        self.assertEqual(updated.tolist(), [0, 1, 3, 5, 2, 4, 6])
        self.assertEqual(frozen.tolist(), [0, 1, 2, 3, 5, 4, 6])
        self.assertEqual(diverse[:2].tolist(), [0, 6])
        self.assertTrue(min(info["a_lt_d"], info["a_eq_d"], info["a_gt_d"]) > 0)

    def test_frozen_inspection_and_no_first_step_comparison(self):
        a = np.zeros(N, dtype=np.float32)
        a[5], a[1], a[0] = .5, .375, .25
        g = np.eye(N, dtype=np.float32)
        g[1, 0] = g[0, 1] = 1
        frozen, frozen_info = self.check(a, g, 3, "frozen")
        updated, info = self.check(a, g, 3, "joint")
        self.assertEqual(frozen.tolist(), updated.tolist())
        self.assertEqual(frozen_info["a_lt_d"], 2)
        self.assertEqual(info["a_gt_d"], 1)
        self.assertEqual((frozen_info["last_score"], info["last_score"]), (.25, 0))
        _, inspection = self.check(a, g, 2, "diverse")
        self.assertGreater(inspection["last_score"], inspection["first_score"])

    def test_single_step_and_full_ties(self):
        for v, cos in ((0., 1.), (2., -1.), (1., 0.)):
            a = np.full(N, v, dtype=np.float32)
            g = np.full((N, N), cos, dtype=np.float32)
            for mode in MODES:
                one, stats = self.check(a, g, 1, mode)
                self.assertEqual(one.tolist(), [0])
                self.assertIsNone(stats["last_score"])
                order, info = self.check(a, g, N, mode)
                np.testing.assert_array_equal(order, np.arange(N))
                self.assertEqual(info["a_eq_d"], N - 1)

    def test_clipping_and_fp32_ties(self):
        a = np.full(N, 2, dtype=np.float32)
        g = np.ones((N, N), dtype=np.float32)
        g[0, 1:5] = g[1:5, 0] = [2 ** -26, 0, -1.001, 1.001]
        g[3, 1:3] = g[1:3, 3] = 0
        g[1, 2] = g[2, 1] = 0
        for mode in MODES:
            order, info = self.check(a, g, 5, mode)
            self.assertEqual(order.tolist(), [0, 3, 1, 2, 4])
            self.assertEqual(info["a_eq_d"], 1)
            self.assertEqual(info["last_score"], 0.)

    def test_discrete_readonly_strided_inputs(self):
        rng = np.random.default_rng(28)
        a = rng.integers(0, 17, N * 2).astype(np.float32)[::2] / np.float32(8)
        g = rng.integers(-8, 9, (N, N)).astype(np.float32) / np.float32(8)
        g = np.triu(g) + np.triu(g, 1).T
        a, g = a[::-1], g[::-1, ::-1]
        a.flags.writeable = g.flags.writeable = False
        for mode in MODES:
            self.check(a, g, 192, mode)
        self.assertEqual(joint.native()._name, str(joint.SO))

    def test_invalid(self):
        a = np.zeros(N, dtype=np.float32)
        g = np.eye(N, dtype=np.float32)
        for x, y in ((a[:, None], g), (a[:-1], g[:-1, :-1]), (a, g.ravel()),
                     (a, g[:, :-1]), (a.astype(float), g), (a, g.astype(float))):
            with self.assertRaises(ValueError):
                joint.select(x, y, 1, "joint")
        for value in (np.nan, np.inf, -np.inf, -.01, 2.01):
            x = a.copy()
            x[-1] = value
            with self.assertRaises(ValueError):
                joint.select(x, g, 1, "frozen")
        for value in (np.nan, np.inf, -np.inf):
            y = g.copy()
            y[-1, -1] = value
            with self.assertRaises(ValueError):
                joint.select(a, y, 1, "diverse")
        for k in (0, -1, N + 1, 3.5, True, np.bool_(False)):
            with self.assertRaises((ValueError, TypeError)):
                joint.select(a, g, k, "joint")
        with self.assertRaises(ValueError):
            joint.select(a, g, 72, "unknown")


if __name__ == "__main__":
    unittest.main()
