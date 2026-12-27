"""Synthetic CPU R76 trajectory, schedule and cross-witness checks."""
from collections import Counter, defaultdict
from copy import deepcopy
from types import SimpleNamespace as NS
import unittest

import numpy as np
import torch

from arm_checks import VISUAL, EVIDENCE
import source_router as s
import source_verify as v


def r12(a, gram, mode):
    d = np.float32(1.) - np.clip(gram, -1., 1.)
    order = [int(a.argmax())]
    count = Counter()
    while len(order) < s.K:
        row = d[order[:1] if mode == v.FROZEN else order].min(0)
        score = row.copy() if mode == v.DIVERSE else np.minimum(a, row)
        score[order] = -np.inf
        i = int(score.argmax())
        count["a_lt_d" if a[i] < row[i] else "a_gt_d" if a[i] > row[i] else "a_eq_d"] += 1
        order.append(i)
    return np.asarray(order, np.int64), dict(first_score=float(a.max()), last_score=float(score[i]),
                                             nonincreasing=True, **{key: count[key] for key in v.LIMITS})


def evidence(arm, order, info):
    row = dict.fromkeys((*VISUAL, *EVIDENCE), 1)
    row.update(id="synthetic", arm=arm, k=s.K, order=order.tolist(), selected=sorted(order.tolist()),
               readout_arm=arm, **info)
    return row


def fixture(a, gram):
    field = NS(p=NS(query=object()), bank=object(), a=torch.from_numpy(a), gram=gram)
    group = {arm: evidence(arm, *s.pick(field, arm)) for arm in s.ALL}
    maps, g = s.row_signature(a), s.row_signature(gram)
    base = {}
    for tag in v.BASIS["R12"]:
        order, trace = r12(a, gram, tag)
        base[tag] = evidence(tag, order, dict(maps_sha=maps, gram_sha=g, **trace))
    for tag in v.BASIS["R01"]:
        base[tag] = evidence(tag, np.argsort(-a, kind="stable")[:s.K], dict(maps_sha=maps))
    base[v.C18] = dict(base[v.JOINT], arm=v.C18, branch="L", merger_sha=maps)
    return field, group, base


class Source(unittest.TestCase):
    def test_farther_and_negative(self):
        # Directional fixture also catches accidental transposes of G[p,i].
        a = np.zeros(s.N, np.float32)
        a[:3] = (1., .625, .5)
        gram = np.ones((s.N, s.N), np.float32)
        gram[0, 1], gram[0, 2], gram[1, 2] = -.75, -.125, .125
        state = s.compute(a, gram)
        order, info = s.evaluate(state, s.PRIMARY)
        np.testing.assert_array_equal(order, np.arange(s.K))
        self.assertEqual(info["penalty"]["negative"], s.K-3)
        self.assertEqual(info["metrics"]["neg_first"], 4)
        self.assertEqual(info["penalty"]["farther"], 1)
        self.assertEqual(info["metrics"]["strict_advantage"], .125)
        self.assertEqual(info["metrics"]["strict_excess"], .25)
        z = state["parts"][s.PRIMARY][2]
        self.assertEqual(z["source_step"][2], 1)
        self.assertEqual(z["score"][2], .125)
        self.assertEqual(z["score"][-1], -1.)
        gram[1, 2] = .25
        _, info = s.evaluate(s.compute(a, gram), s.PRIMARY)
        self.assertEqual(info["penalty"]["farther"], 0)
        self.assertEqual(info["metrics"]["farther_tie"], 1)

    def test_binding_and_audit(self):
        rng = np.random.default_rng(76)
        a = rng.random(s.N, dtype=np.float32)
        q = rng.normal(size=(s.N, 37)).astype(np.float32)
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        field, group, base = fixture(a, q @ q.T)
        v.verify(group, base)
        v.verify({arm: group[arm] for arm in s.ARMS}, base)
        _, _, _, state = field._r76
        parent = state["parts"][s.PRIMARY][2]["offset"]
        rotate = state["parts"]["r76_rotate"][2]["offset"]
        self.assertEqual(parent[0], rotate[0])
        np.testing.assert_array_equal(np.roll(parent[1:], 95), rotate[1:])
        self.assertNotEqual(group[s.PRIMARY]["schedule_sha"], group["r76_rotate"]["schedule_sha"])
        totals, pairs, hist = (defaultdict(Counter) for _ in range(3))
        v.aggregate(group, base, totals, pairs, hist, ("test", "p", "A", "normal", "L"))
        self.assertEqual((len(totals), len(pairs), len(hist)), (5, 10, 3))
        self.assertEqual(sum(c["source_steps"] for c in totals.values()), s.K)
        for key in ("maps_sha", "gram_sha", "a192_sha", "trace_binding", "multiset_sha", "action", "order"):
            other = deepcopy(group)
            other[s.PRIMARY][key] = "drift"
            with self.subTest(key=key), self.assertRaises(AssertionError):
                v.verify(other, base)
        state["parts"][s.PRIMARY][2]["source_step"][2] = 77
        with self.assertRaises(AssertionError):
            s.independent(state)
        with self.assertRaises(ValueError):
            s.pick(field, s.PRIMARY, 72)
        field.p.query = object()
        with self.assertRaises(AssertionError):
            s.pick(field, s.PRIMARY)

    def test_all_ties(self):
        a = np.zeros(s.N, np.float32)
        _, group, base = fixture(a, np.ones((s.N, s.N), np.float32))
        v.verify(group, base)
        for row in group.values():
            self.assertEqual(row["order"], list(range(s.K)))
            self.assertEqual(row["penalty"]["negative"], 0)
            self.assertEqual(row["penalty"]["first_nonpositive"], 1)
            self.assertEqual(row["penalty"]["a_eq_d"], s.K-1)
        with self.assertRaises(KeyError):
            s.needs("unregistered")


if __name__ == "__main__":
    unittest.main()
