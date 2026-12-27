"""Synthetic CPU-only checks for R73, using the independently built selector."""
from collections import Counter, defaultdict
from copy import deepcopy
from types import SimpleNamespace as NS
import unittest

import numpy as np
import torch

from arm_checks import VISUAL, EVIDENCE
import pivot_router as p
import pivot_verify as v


def fixture():
    q = torch.eye(p.N, p.N+1)
    coeff = torch.linspace(.2, .8, p.N)
    coeff[0] = 1.
    bank = q*coeff[:, None]
    bank[:, -1] = torch.sqrt(1. - coeff.square())
    a, _ = p.lp._similarities(q, bank)
    nn = p.lp.neighbors(q, bank, verify=True)
    return NS(a=a, gram=(q@q.T).numpy(), query=q, normal=bank, indices=nn,
              residual=p.lp._residual_gram(q, bank, nn).numpy(), p=NS(query=q), bank=object())


def evidence(arm, order, info):
    row = dict.fromkeys((*VISUAL, *EVIDENCE), 1)
    row.update(arm=arm, id="synthetic", k=p.K, selected=sorted(order.tolist()), order=order.tolist(),
               readout_arm=arm, **info)
    return row


class TestPivotRouter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f = fixture()
        cls.group = {arm: evidence(arm, *p.pick(cls.f, arm)) for arm in p.ALL}
        row = cls.group[p.PRIMARY]
        cls.base = {a: dict(row, arm=a) for arms in v.SOURCES_OLD.values() for a in arms}
        cls.base[v.C18].update(branch="L", merger_sha=row["maps_sha"], maps_sha="four")

    def test_physical(self):
        f = self.f
        self.assertEqual(p.needs(p.PRIMARY), ((), ("merger",)))
        with self.assertRaises(KeyError):
            p.needs("unknown")
        with self.assertRaises(ValueError):
            p.pick(f, p.PRIMARY, 72)
        current = f.p.query
        f.p.query = object()
        try:
            with self.assertRaises(AssertionError):
                p.pick(f, p.PRIMARY)
        finally:
            f.p.query = current
        v.verify(self.group, self.base)
        self.assertEqual(self.group[p.PRIMARY]["fallback"], 1)
        self.assertEqual(self.group[p.PRIMARY]["order"][0], 1)
        self.assertEqual(self.group[p.ARMS[-1]]["direction_sha"], p.row_signature(f.residual))
        self.assertEqual(self.group[p.ARMS[-2]]["metrics"]["first_score"], 1.)
        self.assertTrue(all(x["terminal_gap"] is not None for x in self.group[p.CHECK]["oracle"].values()))
        totals, pairs = defaultdict(Counter), defaultdict(Counter)
        v.aggregate(self.group, self.base, totals, pairs, ("s", "p", "A", "normal", "L"))
        self.assertEqual((len(totals), len(pairs)), (7, 21))
        self.assertTrue(all(t["images"] == 1 and t["selected"] == 192 for t in totals.values()))

    def test_reject_drift(self):
        for key in ("trace_sha", "direction_sha", "first_nn", "mode", "order", "selected",
                    "gram_sha", "branch", "full_nn", "fallback", "source"):
            group = deepcopy(self.group)
            group[p.PRIMARY][key] = "changed"
            with self.subTest(key=key), self.assertRaises(AssertionError):
                v.verify(group, self.base)
        group = deepcopy(self.group)
        group[p.CHECK]["oracle"][p.PRIMARY]["terminal_gap"] = 1.e-4
        with self.assertRaises(AssertionError):
            v.verify(group, self.base)

    def test_zero_weight_and_rank(self):
        a = np.zeros(p.N, np.float32)
        g = np.eye(p.N, dtype=np.float32)
        for mode in ("span", "line", "frozen"):
            order, t = p.core.select(a, g, p.K, mode)
            meta, metrics = p.certificate(a, order, t, mode, "a")
            self.assertEqual(meta["fallback_reason"], "weight")
            self.assertEqual(meta["zero_score_steps"], p.K)
            self.assertEqual(meta["first_fallback"], 2)
            self.assertEqual(metrics["remaining"], p.N-p.K)
            self.assertEqual(p.terminal(g, order, np.asarray(t["final_novelty"]), mode, t), 0.)
            order, t = p.core.select(a, np.ones_like(g), p.K, mode, weight="one")
            meta, _ = p.certificate(a, order, t, mode, "one")
            self.assertEqual(meta["fallback_reason"], "rank" if mode == "span" else "coverage")
            self.assertEqual(meta["zero_score_steps"], p.K-1)
            np.testing.assert_array_equal(order, np.arange(p.K))
            if mode == "span":
                self.assertIsNone(p.terminal(g, order, np.asarray(t["final_novelty"]), mode, t))

    def test_terminal_and_prefix(self):
        _, _, _, a, grams, parts = self.f._r73
        for arm in (p.PRIMARY, p.ARMS[1], p.ARMS[2]):
            order, trace, _ = parts[arm]
            src, mode, weight = p.MODES[arm]
            b = p.correlation(grams[src])
            bad = np.asarray(trace["final_novelty"]).copy()
            uid = np.setdiff1d(np.arange(p.N), order)[0]
            bad[uid] = 0. if bad[uid] > .5 else 1.
            with self.assertRaises(AssertionError):
                p.terminal(b, order, bad, mode, trace)
            suspect = deepcopy(trace)
            suspect["score"][1] += .01
            with self.assertRaises(AssertionError):
                p.certificate(a, order, suspect, mode, weight)
            suspect = deepcopy(trace)
            suspect["active"][1] -= 1
            with self.assertRaises(AssertionError):
                p.independent(a, grams, {**parts, arm: (order, suspect, {})})


if __name__ == "__main__":
    unittest.main()
