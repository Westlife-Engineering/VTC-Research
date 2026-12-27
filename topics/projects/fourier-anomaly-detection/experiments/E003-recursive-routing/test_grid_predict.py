"""R82. Synthetic CPU checks, including cues that a grid-only arm must not inspect."""
from copy import deepcopy
import json
from types import SimpleNamespace as NS
import unittest

import numpy as np

import grid_predict as gp
import grid_predict_verify as audit


class Forbidden:
    def __array__(self, *args, **kwargs):
        raise AssertionError("unexpected Gram access")


class Input:
    def __init__(self, x):
        self.p = NS(query=object())
        self.bank = object()
        self.a = NS(cpu=lambda: NS(numpy=lambda: x))
        self.allow_gram = False

    @property
    def gram(self):
        if not self.allow_gram:
            raise AssertionError("grid-only arm requested Gram")
        return np.eye(576, dtype=np.float32)


def branch_edge():
    x = np.where(np.arange(576) % 24 <= 5, 1.875, .125).astype(np.float32)
    x[[0, 10, 5, 6]] = [2., 0., 1.75, .0625]
    return x


class GridPredict(unittest.TestCase):
    def test_independent_prefix_and_smaller_budget(self):
        rng = np.random.default_rng(82)
        vectors = rng.normal(size=(576, 27)).astype(np.float32)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        gram = vectors@vectors.T
        a = rng.random(576, dtype=np.float32)
        a.flags.writeable = gram.flags.writeable = False
        records = {}
        for arm in gp.ARMS:
            g = gram if arm == gp.GRAM else Forbidden()
            order, info = gp.select(a, arm, gram=g, verify=True)
            json.dumps(info, allow_nan=False)
            self.assertEqual(order.dtype, np.int64)
            self.assertEqual(len(set(order)), 192)
            self.assertEqual(order[:2].tolist(), [int(a.argmax()), int(a.argmin())])
            short, _ = gp.select(a, arm, 72, gram=g)
            np.testing.assert_array_equal(short, order[:72])
            self.assertEqual(info["metrics"]["remaining"], 384)
            self.assertEqual(info["steps"], gp.FROZEN.get(arm, 191)+1)
            records[arm] = order
        for online, frozen in ((gp.GRID, gp.GRID_FROZEN), (gp.BLIND, gp.BLIND_FROZEN)):
            np.testing.assert_array_equal(records[online][:3], records[frozen][:3])
            self.assertFalse(np.array_equal(records[online], records[frozen]))
        p = np.random.default_rng(42).permutation(576)
        np.testing.assert_array_equal(gp.BLIND_GRID, gp.REAL[np.ix_(p, p)])
        self.assertEqual(gp.REAL[0, 575], 2*23**2)

    def test_equal_distance_prefers_earlier_and_gram_is_directional(self):
        a = np.full(576, 1.25, np.float32)
        a[[2, 0, 1]] = [2., 0., .125]
        order, info = gp.select(a, gp.GRID, 3, verify=True)
        self.assertEqual(order.tolist(), [2, 0, 1])
        self.assertEqual(info["metrics"]["distance_ties"], 1)
        self.assertEqual(info["metrics"]["last_error"], 1.875)
        gram = np.eye(576, dtype=np.float32)
        gram[0, 1] = 1.1
        gram[2, 1] = -1.1
        direct, _ = gp.select(a, gp.GRAM, 3, gram=gram, verify=True)
        reverse, _ = gp.select(a, gp.GRAM, 3, gram=gram.T, verify=True)
        self.assertEqual(direct.tolist(), [2, 0, 3])
        self.assertEqual(reverse.tolist(), [2, 0, 1])

    def test_reassignment_can_increase_error(self):
        a = branch_edge()
        actual, info = gp.select(a, gp.GRID, 4, verify=True)
        fixed, other = gp.select(a, gp.GRID_FROZEN, 4, verify=True)
        self.assertEqual(actual.tolist(), [0, 10, 5, 6])
        self.assertEqual(fixed.tolist(), [0, 10, 5, 1])
        self.assertEqual(info["metrics"]["increases"], 1)
        self.assertEqual(info["metrics"]["last_error"], 1.6875)
        self.assertEqual(other["metrics"]["increases"], 0)
        self.assertGreater(info["metrics"]["reassignments"], other["metrics"]["reassignments"])

    def test_ties_extremes_and_least(self):
        a = np.ones(576, np.float32)
        gram = np.ones((576, 576), np.float32)
        for arm in gp.ARMS:
            for k in (1, 2, 192):
                order, info = gp.select(a, arm, k, gram=gram, verify=True)
                np.testing.assert_array_equal(order, np.arange(k))
                stats = info["metrics"]
                self.assertEqual(stats["zero_steps"], k-1)
                self.assertEqual(stats["tie_steps"], k-1)
                self.assertEqual(stats["exact"], 576-k)
        a[25] = a[35] = 2.
        a[33] = 0.
        keep, info = gp.select(a, gp.LEAST, 576, verify=True)
        self.assertEqual(keep[:3].tolist(), [25, 33, 0])
        self.assertEqual(keep[-1], 35)
        self.assertEqual(info["metrics"]["remaining"], 0)
        self.assertEqual(info["metrics"]["mean_abs"], 0.)

    def test_worker_and_evidence(self):
        from arm_checks import VISUAL, EVIDENCE
        f = Input(branch_edge())
        group = {}
        for arm in gp.ALL:
            f.allow_gram = arm == gp.GRAM
            order, info = gp.pick(f, arm)
            row = dict.fromkeys((*VISUAL, *EVIDENCE), 1)
            row.update(id="synthetic", arm=arm, k=192, selected=sorted(order.tolist()), order=order.tolist(), **info)
            group[arm] = row
        original = dict(group[gp.CHECK], arm="A192")
        merger = dict(original, arm="merger-only")
        parent = dict(original, arm=audit.PARENT, branch="H",
                      merger_sha=merger["maps_sha"], gram_sha=group[gp.GRAM]["gram_sha"])
        refs = {r["arm"]: r for r in (original, merger, parent)}
        audit.verify(group, refs)
        audit.verify({arm: group[arm] for arm in gp.ARMS}, refs)
        for arm, c in audit.summarize(group, refs):
            self.assertEqual(c["overlap_"+arm[4:]], 192)
            self.assertEqual(c["same_"+arm[4:]], 1)
        for arm, key in ((gp.GRID, "a_hex"), (gp.GRAM, "gram_sha")):
            bad = deepcopy(group)
            bad[arm][key] = "00"
            with self.assertRaises(AssertionError):
                audit.verify(bad, refs)
        bad = deepcopy(group)
        bad[gp.BLIND]["metrics"]["mean_abs"] = -1.
        with self.assertRaises(AssertionError):
            audit.verify(bad, refs)

    def test_invalid_input(self):
        a = np.zeros(576, dtype=np.float32)
        for invalid in (a[:-1], a.astype(float), a-1, a+3, np.full_like(a, np.nan)):
            with self.assertRaises(ValueError):
                gp.select(invalid, gp.GRID)
        for k in (0, 577, True):
            with self.assertRaises(ValueError):
                gp.select(a, gp.GRID, k)
        for gram in (None, a, np.eye(576), np.full((576, 576), np.inf, np.float32)):
            with self.assertRaises(ValueError):
                gp.select(a, gp.GRAM, gram=gram)
        with self.assertRaises(KeyError):
            gp.select(a, "unknown")


if __name__ == "__main__":
    unittest.main()
