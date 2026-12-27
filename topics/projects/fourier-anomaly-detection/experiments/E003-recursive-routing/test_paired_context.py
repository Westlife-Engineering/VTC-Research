"""R59 synthetic CPU tests. Worker dependencies are stand-ins."""
from copy import deepcopy
from hashlib import sha256
import json
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np

import paired_context as p
import paired_context_verify as v


IMAGE = "0123456789abcdef"*4


def fixture():
    rng = np.random.default_rng(590)
    a = rng.integers(0, 21, 576).astype(np.float32)/np.float32(10)
    gram = rng.integers(-11, 12, (576, 576)).astype(np.float32)/np.float32(10)
    gram = np.triu(gram, 1)
    gram += gram.T.copy()
    np.fill_diagonal(gram, 1.)
    # Reference from the full prefix, with fresh distances rather than running minima.
    d = np.float32(1)-np.clip(gram, np.float32(-1), np.float32(1))
    order = [int(a.argmax())]
    for _ in range(191):
        score = np.minimum(d[order].min(0), a)
        score[order] = -1.
        order.append(int(score.argmax()))
    return np.asarray(order, dtype=np.int64), a, gram


def row_case(low=False):
    from arm_checks import EVIDENCE, VISUAL
    order, a, gram = fixture()
    action = "X_RO_2_FO" if low else "j12_joint"
    base = dict.fromkeys((*VISUAL, *EVIDENCE, *v.GATE), 1)
    base.update(arm=p.PARENT, id="toy", k=192, n=576, text_rows=37, branch="L" if low else "H",
                gate_arm="e17_p_no_mean", steps=192, x=None, residual_used=low, action=action,
                tracks={action: 192}, dual=False, local_used=False, visual_hash=IMAGE,
                order=order.tolist(), selected=sorted(order.tolist()),
                merger_sha=sha256(a.tobytes()).hexdigest(), gram_sha=sha256(gram.tobytes()).hexdigest())
    if not low:
        results = p.plan(order, a, gram, IMAGE)
        proofs = v.confirm(order, a, gram, IMAGE, results)
    group = {}
    for arm in p.ALL:
        row = dict(deepcopy(base), arm=arm, parent_arm=p.PARENT,
                   intervention=None if low or arm == p.CHECK else arm)
        if not low:
            idx, trace = results[arm]
            row.update(order=idx.tolist(), selected=sorted(idx.tolist()), proof_sha=proofs[arm], **trace)
        group[arm] = row
    return group, base, None if low else a


class PairedContextTest(unittest.TestCase):
    def test_prefix_and_all_locks(self):
        order, a, gram = fixture()
        snapshots = [x.copy() for x in (order, a, gram)]
        self.assertEqual(v.mother(a, gram), order.tolist())
        results = p.plan(order, a, gram, IMAGE)
        self.assertEqual(list(results), p.ALL)
        proofs = v.confirm(order, a, gram, IMAGE, results)
        self.assertEqual(set(proofs), set(p.ALL))
        target = results[p.SIM][0][96:]
        bins = np.argsort(np.argsort(a, kind="stable"))//24
        for name, (new, trace) in results.items():
            self.assertEqual(tuple(trace), p.TRACE)
            json.dumps(trace, allow_nan=False)
            self.assertEqual(new.dtype, np.int64)
            self.assertEqual(len(set(new)), 192)
            np.testing.assert_array_equal(new[:96], order[:96])
            self.assertEqual(trace["j_overlap"], len(set(order[96:]) & set(new[96:])))
            self.assertEqual(trace["sim_overlap"], len(set(target) & set(new[96:])))
            if name in (p.BLIND, p.FAR, p.NEAR):
                np.testing.assert_array_equal(bins[new[96:]], bins[target])
                self.assertEqual(trace["hist"], results[p.SIM][1]["hist"])
        for x, old in zip((order, a, gram), snapshots, strict=True):
            np.testing.assert_array_equal(x, old)
        bad = order.copy()
        bad[190:] = bad[190:][::-1]
        with self.assertRaises(AssertionError):
            v.confirm(bad, a, gram, IMAGE, results)
        results[p.FAR][0][101] = 999
        with self.assertRaises(AssertionError):
            v.confirm(order, a, gram, IMAGE, results)

    def test_all_ties_and_seed(self):
        order = np.arange(192)
        a = np.zeros(576, dtype=np.float32)
        gram = np.zeros((576, 576), dtype=np.float32)
        results = p.plan(order, a, gram, IMAGE)
        v.confirm(order, a, gram, IMAGE, results)
        for mode in (p.SIM, p.FREE, p.FAR, p.NEAR):
            np.testing.assert_array_equal(results[mode][0], order)
        self.assertEqual(results[p.SIM][1]["fallback"], 96)
        self.assertEqual(results[p.SIM][1]["lower"], 0)
        blind, stats = results[p.BLIND]
        self.assertEqual(stats["same_input"], 1)
        self.assertEqual(stats["same_order"], 0)
        for b in range(4, 8):
            seed = int(sha256(f"42/r59/{IMAGE}/bin/{b}".encode()).hexdigest(), 16)
            expected = np.random.default_rng(seed).permutation(np.arange(24*b, 24*(b+1)))
            np.testing.assert_array_equal(blind[24*b:24*(b+1)], expected)
        other, _ = p.select(order, a, gram, "a"*64, p.BLIND)
        self.assertFalse(np.array_equal(other, blind))

    def test_strict_fallback_and_unclipped_gram(self):
        order = np.arange(192)
        a = np.ones(576, dtype=np.float32)
        gram = np.zeros((576, 576), dtype=np.float32)
        a[96] = .25
        a[97] = .25
        gram[0, 96] = 1.
        gram[0, 97] = np.nextafter(np.float32(1), np.float32(2))
        gram[1, 96] = -.5
        gram[1, 99] = .75
        gram[0, 98] = -.75
        results = p.plan(order, a, gram, IMAGE)
        sim, trace = results[p.SIM]
        self.assertEqual(sim[96:100].tolist(), [97, 96, 98, 99])
        self.assertEqual((trace["lower"], trace["fallback"]), (2, 94))
        self.assertTrue(trace["same_input"] and not trace["same_order"])
        self.assertEqual(results[p.FREE][0][97], 99)
        self.assertEqual(results[p.FAR][0][96], 96)
        self.assertEqual(results[p.NEAR][0][96], 96)
        self.assertEqual(results[p.FAR][1]["hist"], trace["hist"])

    def test_spatial_tie_and_occupied_bin(self):
        # Anchor 25 has two eligible equidistant neighbors in the target bin.
        order = np.r_[25, np.arange(96, 191), np.arange(191, 287)]
        a = np.ones(576, dtype=np.float32)
        a[[24, 26]] = 0
        a[25] = .25
        a[300:321] = .5
        gram = np.zeros((576, 576), dtype=np.float32)
        gram[25, 26] = 1.
        gram[25, 300] = -.5
        results = p.plan(order, a, gram, IMAGE)
        self.assertEqual(results[p.SIM][0][96], 26)
        self.assertEqual(results[p.NEAR][0][96], 24)
        self.assertEqual(results[p.FAR][0][96], 300)
        self.assertGreater(a[results[p.FAR][0][96]], a[25])
        for new, _ in results.values():
            self.assertEqual(len(set(new)), 192)

    def test_post_worker_checks(self):
        for low in (True, False):
            group, base, a = row_case(low)
            v.verify(group, base, a)
            group.pop(p.CHECK)
            v.verify(group, base, a)
            bad = ("score", "signals", "gram_sha") if low else (
                "proof_sha", "hist", "cos_sum", "d2_sum", "lower", "sim_fallback",
                "j_overlap", "same_input", "parent_order_sha", "sim_bins_sha")
            for key in bad:
                with self.subTest(key=key):
                    changed = deepcopy(group)
                    changed[p.SIM][key] = 777
                    with self.assertRaises(AssertionError):
                        v.verify(changed, base, a)

    def test_validation(self):
        order, a, gram = fixture()
        for bad in (order[:191], order+576, np.zeros(192, int), order.astype(float)):
            with self.assertRaises(ValueError):
                p.plan(bad, a, gram, IMAGE)
        for bad in (a[:575], a+3, a.astype(float), np.full_like(a, np.nan)):
            with self.assertRaises(ValueError):
                p.plan(order, bad, gram, IMAGE)
        for bad in (gram[:575], gram.astype(float), np.full_like(gram, np.inf)):
            with self.assertRaises(ValueError):
                p.plan(order, a, bad, IMAGE)
        with self.assertRaises(ValueError):
            p.plan(order, a, gram, "X"*64)
        with self.assertRaises(KeyError):
            p.select(order, a, gram, IMAGE, "other")

    def test_worker_identity_and_no_low_context(self):
        order, a, gram = fixture()
        for low in (True, False):
            info = dict(steps=192, gate_arm="gate", action="lf" if low else "j",
                        branch="L" if low else "H", merger_sha="m", gram_sha="g")
            host = NS(NO_MEAN="gate", JOINT="j", bg=NS(old=NS(LOW_FIXED="lf")),
                      needs=lambda arm: ((8, 16, 24), ("merger", "layer8", "layer16", "layer24")),
                      _fit=lambda b, gate: ("fit", 0),
                      _execute=Mock(return_value=(order, dict(info, bank_bytes=1))),
                      pick=Mock(return_value=(order, dict(info, bank_bytes=2))))
            f = NS(bank=object(), p=NS(query=object()))
            if not low:
                f.a, f.gram = NS(cpu=lambda: NS(numpy=lambda: a)), gram
            standins = {"live_cuts": host, "runio": NS(sha_tensor=lambda x: IMAGE),
                        "route_arms": NS(row_signature=lambda x: "m" if x is a else "g")}
            with patch.dict(sys.modules, standins):
                for arm in p.ALL:
                    x, facts = p.pick(f, arm)
                    if low or arm == p.CHECK:
                        np.testing.assert_array_equal(x, order)
                    self.assertEqual("proof_sha" in facts, not low)
                    self.assertNotIn("bank_bytes", facts)
                host._execute.assert_called_once_with(f, p.PARENT, "fit", 192, True)
                host.pick.assert_called_once_with(f, p.PARENT, 192)
                f.p.query = object()
                with self.assertRaises(ValueError):
                    p.pick(f, p.SIM)
                with self.assertRaises(ValueError):
                    p.pick(f, p.SIM, 72)


if __name__ == "__main__":
    unittest.main()
