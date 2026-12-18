import unittest

import numpy as np
from sklearn.metrics import average_precision_score

import level_ops as ops


def fixture():
    q = [{"id": f"image{i}", "category": ("a", "b")[i % 2], "group_id": f"image{i}"}
         for i in range(6)]
    refs = {cat: [{"group_id": f"{cat}-ref{i}"} for i in range(12)] for cat in ("a", "b")}
    features = np.array([[0.25, -1., 0.25, 0.25], [0., -1., 0., 0.],
                         [0., -0.5, 0., 0.], [0.75, -1., 0.75, 0.75],
                         [0., 0., 0., 0.], [-1., -1., -1., -1.]])
    n = len(q)
    x = np.full((n, len(ops.tier_design.ARMS)), np.nan)
    x[:, :64] = np.arange(n * 64).reshape(n, 64) / 13.
    choices = np.full((n, len(ops.tier_design.PATHS)), -1, dtype=np.int16)
    shift = np.full(choices.shape, np.nan)
    decisions = {}
    for j, (signal, mode, threshold) in enumerate(ops.GROUPS):
        mode_start = 4 * ops.L4.index(mode)
        for i, risk in enumerate(features):
            s = risk[0] if signal == "MS1339" else sum(risk) / 4
            base = sum(s + d >= threshold for d in (0.75, 0., -0.75))
            lower = base if base == 3 else sum(min(risk) + d >= threshold for d in (0.75, 0., -0.75))
            decisions[i, j] = base, lower
            for rule, level in (("base", base), ("lower", lower)):
                arm = ops.tier_design.key(signal, mode, threshold, rule)
                # Each category/mode has its own fixed table. Different levels
                # can share an endpoint, as they can in P20b.
                endpoint = int(ops.tier_design.HOST[8 * (i % 2) + mode_start + min(level, 2)])
                offset = (i % 2 + 1) * (endpoint - 10) / 7
                k = ops.tier_design.PATHS.index(arm)
                choices[i, k], shift[i, k] = endpoint, offset
                actual = x[i, endpoint]
                only = x[i, ops.ALL.index("AP192")] + offset
                for prefix, val in (("", actual), ("ONLY_", only), ("REM_", actual - offset)):
                    x[i, ops.tier_design.ARMS.index(prefix + arm)] = val
    return q, refs, x, {"choices": choices, "shift": shift}, features, decisions


class LevelOpsTest(unittest.TestCase):
    def test_inventory(self):
        self.assertEqual((len(ops.GROUPS), len(ops.PATHS), len(ops.ARMS)), (132, 1056, 3232))
        self.assertEqual(ops.ARMS[:64], ops.common.ALL)
        self.assertEqual(ops.GROUPS[::33], tuple((s, m, -64.) for s in ("MS1339", "mean")
                                               for m in ("U4", "Min4")))
        self.assertEqual(len(ops.CHECKS), 264)
        for j, group in enumerate(ops.GROUPS):
            for mask in range(8):
                arm = ops.SEEN[(*group, mask)]
                self.assertEqual((j * 8 + mask, mask), (ops.PATH_INDEX[arm], ops.DESIGN[arm]["mask"]))
                self.assertEqual(ops.ARM_INDEX[arm], 64 + j * 8 + mask)
                self.assertEqual(ops.ARM_INDEX["ONLY_" + arm], 1120 + j * 8 + mask)
                self.assertEqual(ops.ARM_INDEX["REM_" + arm], 2176 + j * 8 + mask)

    def test_all_atoms_and_fixed_highest(self):
        base = np.array([[1, 2, 2, 0, 1, 2, 3]])
        lower = np.array([[0, 0, 1, 0, 1, 2, 3]])
        got = ops._switches(base, lower)[0]
        expected = [[bool(atom & mask) for mask in range(8)] for atom in (1, 2, 4, 0, 0, 0, 0)]
        np.testing.assert_array_equal(got, expected)
        with self.assertRaisesRegex(ValueError, "domain"):
            ops._switches(np.array([[3]]), np.array([[2]]))
        with self.assertRaisesRegex(ValueError, "domain"):
            ops._switches(np.array([[0]]), np.array([[1]]))

    def test_all_scores_against_scalar_route(self):
        q, refs, parent, parent_meta, features, expected = fixture()
        query, x, meta = ops._assemble(q, refs, parent, parent_meta, features)
        self.assertIs(query, q)
        self.assertEqual(x.shape, (len(q), 3232))
        self.assertEqual(meta["choices"].shape, (len(q), 1056))
        self.assertEqual(meta["base_level"].shape, (len(q), 132))
        self.assertEqual(meta["lower_level"].shape, (len(q), 132))
        np.testing.assert_array_equal(x[:, :64], parent[:, :64])
        bit = {(1, 0): 1, (2, 0): 2, (2, 1): 4}
        for (i, j), levels in expected.items():
            self.assertEqual((meta["base_level"][i, j], meta["lower_level"][i, j]), levels)
            group = ops.GROUPS[j]
            for mask in range(8):
                arm = ops.SEEN[(*group, mask)]
                chosen = ops.tier_design.key(*group, "lower" if mask & bit.get(levels, 0) else "base")
                p = ops.tier_design.PATHS.index(chosen)
                k = ops.PATH_INDEX[arm]
                self.assertEqual(meta["choices"][i, k], parent_meta["choices"][i, p])
                self.assertEqual(meta["shift"][i, k], parent_meta["shift"][i, p])
                for prefix in ("", "ONLY_", "REM_"):
                    self.assertEqual(x[i, ops.ARM_INDEX[prefix + arm]],
                                     parent[i, ops.tier_design.ARMS.index(prefix + chosen)])

    def test_witnesses_fail_closed(self):
        q, refs, parent, parent_meta, features, _ = fixture()
        for prefix in ("", "ONLY_", "REM_"):
            i = ops.tier_design.ARMS.index(prefix + ops.CHECKS[ops.PATHS[7]])
            original = parent[0, i]
            parent[0, i] += 1.
            with self.assertRaisesRegex(ValueError, "P20b score mismatch"):
                ops._assemble(q, refs, parent, parent_meta, features)
            parent[0, i] = original

    def test_grouping_fails_closed(self):
        q, refs, parent, parent_meta, features, _ = fixture()
        refs["a"][0]["group_id"] = q[0]["group_id"]
        with self.assertRaisesRegex(ValueError, "reference overlap"):
            ops._assemble(q, refs, parent, parent_meta, features)
        refs["a"][0]["group_id"] = "a-ref0"
        parent_meta["shift"][0, ops.tier_design.PATHS.index(ops.CHECKS[ops.PATHS[7]])] += 1.
        with self.assertRaisesRegex(ValueError, "inconsistent P20b shift"):
            ops._assemble(q, refs, parent, parent_meta, features)

    def test_split_rejected(self):
        with self.assertRaisesRegex(ValueError, "unknown P20e split"):
            ops.data("dev", "VisA", "unused")


def scalar_prior_ap(y, scores, pi):
    positive = np.flatnonzero(y)
    negative = np.flatnonzero(~y)
    total = 0.
    for i in positive:
        tp = np.count_nonzero(scores[positive] >= scores[i]) / len(positive)
        fp = np.count_nonzero(scores[negative] >= scores[i]) / len(negative)
        total += pi * tp / (pi * tp + (1 - pi) * fp)
    return total / len(positive)


class PriorAPTest(unittest.TestCase):
    def test_empirical_prevalence_matches_sklearn_across_blocks(self):
        rng = np.random.default_rng(807)
        y = rng.random(37) < 0.3
        scores = rng.integers(-5, 6, (len(y), 271))
        scores[:, 0] = 0
        expected = [average_precision_score(y, col) for col in scores.T]
        got = ops.prior_ap(y, scores, [np.mean(y)])
        np.testing.assert_allclose(got, [expected], rtol=0., atol=1e-14)

    def test_tie_blocks_prevalence_and_monotonicity(self):
        y = np.array([True, False, False, True, True, False])
        scores = np.array([[9, 9, 7], [9, 6, 7], [8, 6, 7], [8, 9, 7], [8, 8, 7], [6, 6, 7]])
        pis = np.array([0.01, 0.1, 0.2, 0.5, 0.9])
        expected = [[scalar_prior_ap(y, col, pi) for col in scores.T] for pi in pis]
        got = ops.prior_ap(y, scores, pis)
        np.testing.assert_allclose(got, expected, rtol=0., atol=1e-15)
        self.assertTrue((np.diff(got, axis=0) >= 0).all())
        np.testing.assert_allclose(got[:, 1], 1., rtol=0., atol=1e-15)
        np.testing.assert_allclose(got[:, 2], pis, rtol=0., atol=1e-15)
        np.testing.assert_array_equal(got, ops.prior_ap(y[::-1], scores[::-1], pis))
        np.testing.assert_array_equal(got[::-1], ops.prior_ap(y, scores, pis[::-1]))

    def test_empty_class_and_input_validation(self):
        for labels in ([], [0, 0], [1, 1]):
            got = ops.prior_ap(labels, np.zeros((len(labels), 3)), [0.1, 0.4])
            self.assertEqual(got.shape, (2, 3))
            self.assertTrue(np.isnan(got).all())
        self.assertEqual(ops.prior_ap([0, 1], [2, 0], []).shape, (0, 1))
        self.assertEqual(ops.prior_ap([0, 1], np.empty((2, 0)), [0.5]).shape, (1, 0))
        self.assertEqual(ops.prior_ap([0, 1], [2, 0], [0.5]).shape, (1, 1))
        for y, scores, pi in (([0, 2], [1, 2], [0.5]), ([0, 1], [1, np.inf], [0.5]),
                              ([0, 1], [1], [0.5]), ([0, 1], [1, 2], [0.0, 1.0])):
            with self.assertRaisesRegex(ValueError, "invalid binary"):
                ops.prior_ap(y, scores, pi)


if __name__ == "__main__":
    unittest.main()
