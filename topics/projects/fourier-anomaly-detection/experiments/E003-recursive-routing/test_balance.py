"""Synthetic CPU-only tests of R68 arithmetic, evidence identity and post-hoc grouping."""
from copy import deepcopy
import json
from types import SimpleNamespace as NS
import unittest

import numpy as np
import torch

import balance as b
import balance_verify as v


def direct(a, gram, k, arm):
    order = [int(a.argmax())]
    scores = []
    while len(order) < k:
        prefix = order if arm not in (b.SIGNED_FROZEN, b.ABSOLUTE_FROZEN) else order[:1]
        values = {i: sum(float(gram[i, j]) for j in prefix) for i in range(len(a)) if i not in order}
        if arm in (b.ABSOLUTE, b.ABSOLUTE_FROZEN):
            winner = max(values, key=lambda i: abs(values[i]))
        else:
            winner = min(values, key=values.get)
        order.append(winner)
        scores.append(values[winner])
    return order, scores


def fake():
    rng = torch.Generator().manual_seed(68)
    x = torch.nn.functional.normalize(torch.randn(576, 9, generator=rng))
    normal = torch.nn.functional.normalize(torch.randn(12*576, 9, generator=rng))
    nn = torch.arange(5760).view(576, 10)
    a = torch.rand(576, generator=rng)
    return NS(p=NS(query=x.bfloat16()), bank=NS(n=12, source_sha="f"*64), a=a,
              indices=nn, normal=normal, query=x)


def group_case():
    from arm_checks import VISUAL, EVIDENCE
    f = fake()
    a, nn = f.a.numpy(), f.indices.numpy()
    group = {}
    base = dict.fromkeys((*VISUAL, *EVIDENCE), 0)
    base.update(k=192, id="sample", role="A", grid=[24, 24])
    for arm in b.ARMS:
        order, info = b.pick(f, arm)
        group[arm] = dict(base, arm=arm, order=order.tolist(), selected=sorted(order.tolist()), **info)
    order = np.argsort(-a, kind="stable")[:192].tolist()
    common = dict(base, order=order, selected=sorted(order), merger_sha=v._hash(a), maps_sha="maps",
                  gram_sha="gram", branch="L", signals={}, gate_arm="gate")
    targets = {arm: dict(common, arm=arm) for arm in ("A192", "merger-only", v.PARENT, v.ONE)}
    targets["merger-only"]["maps_sha"] = v._hash(a)
    targets[v.ONE]["full_nn"] = v._hash(nn)
    return group, targets, a, nn, f.bank.source_sha


class BalanceTest(unittest.TestCase):
    def test_all_steps_against_direct(self):
        rng = np.random.default_rng(680)
        for n in (1, 7, 19):
            a = rng.random(n, dtype=np.float32)
            for gram in (np.zeros((n, n), np.float32), rng.integers(-4, 5, (n, n)).astype(np.float32)):
                for mode in b.ARMS:
                    for k in (1, n):
                        order, scores = b.select(a, gram, k, mode)
                        oracle, expected = direct(a, gram, k, mode)
                        self.assertEqual(order.tolist(), oracle)
                        self.assertEqual(scores.tolist(), expected)
                        np.testing.assert_array_equal(v.prefix(a, gram, order, mode), scores)

    def test_signed_vs_amplitude_and_freezing(self):
        a = np.array([2, 2, 0, 1, 1], np.float32)
        # For the absolute mode the second prefix is [0,2]. The large entries
        # for row 1 cancel, ruling out a sum of per-column absolute values.
        gram = np.array([[2, -4, 7, -3, 1], [-4, 2, 4, -1, 0], [7, 4, 2, -3, -1],
                         [-3, -1, -3, 2, 0], [1, -8, -1, 0, 1]], np.float32)
        expected = {b.SIGNED: [0, 1, 4], b.SIGNED_FROZEN: [0, 1, 3],
                    b.ABSOLUTE: [0, 2, 3], b.ABSOLUTE_FROZEN: [0, 2, 1]}
        for mode, ids in expected.items():
            order, dots = b.select(a, gram, 3, mode)
            self.assertEqual(order.tolist(), ids)
            np.testing.assert_array_equal(dots, v.prefix(a, gram, order, mode))
        with self.assertRaises(AssertionError):
            v.prefix(a, gram, np.array(expected[b.SIGNED_FROZEN]), b.SIGNED)

    def test_fp64_and_ties(self):
        a = np.zeros(5, np.float32)
        a[3] = 1
        gram = np.zeros((5, 5), np.float32)
        gram[0, 3] = -2
        gram[1, 3] = gram[2, 3] = -1
        gram[2, 0] = -(2.**-27)
        order, dots = b.select(a, gram, 4, b.SIGNED)
        self.assertEqual(order.tolist(), [3, 0, 2, 1])
        self.assertEqual(dots[1], -1.-2.**-27)
        gram.fill(0)
        a[4] = a[3]
        for arm in b.ARMS:
            order, _ = b.select(a, gram, 5, arm)
            self.assertEqual(order.tolist(), [3, 0, 1, 2, 4])
            diag = {}
            v.prefix(a, gram, order, arm, diagnostics=diag)
            self.assertEqual(diag, dict(first_ties=1, tied_steps=3))

    def test_vector_sources_and_geometry(self):
        f = fake()
        actual = b.vectors("ten", f.query, f.normal, f.indices)
        total = torch.zeros_like(f.query)
        for col in f.indices.T:
            total = total + f.normal[col]
        self.assertTrue(torch.equal(actual, f.query-total/10))
        self.assertIs(b.vectors("x", f.query), f.query)
        one = b.vectors("one", f.query, f.normal, f.indices)
        self.assertTrue(torch.equal(one, f.query-f.normal[f.indices[:, 0]]))
        x = torch.tensor([[2., 0.], [2., 0.], [-1., 0.], [1., 0.]])
        material = b.material(x)
        np.testing.assert_array_equal(np.diag(material["b"]), [1., 1., 4., 0.])
        order = np.array([0, 2])
        self.assertEqual(b.moments(material, order), (.25, 2.5))
        bad = material["b"].copy()
        bad[0, 0] += .01
        with self.assertRaises(AssertionError):
            v.verify_matrix(material["e"], x.mean(0).numpy(), (x-x.mean(0)).numpy(), bad)

    def test_worker_and_common_measure(self):
        f = fake()
        common = (f.query - f.normal[f.indices[:, 0]]).double().numpy()
        first = {}
        for arm in reversed(b.ARMS):
            order, info = b.pick(f, arm)
            self.assertEqual(b.needs(arm), ((), ("merger",)))
            json.dumps(info, allow_nan=False)
            self.assertEqual(info["first"], int(f.a.argmax()))
            self.assertEqual(len(set(order)), 192)
            self.assertEqual(info["steps"], 192 if info["update"] else 2)
            delta = common[order].mean(0)-common.mean(0)
            self.assertAlmostEqual(info["one_mean_sq"], float(delta@delta), places=11)
            self.assertAlmostEqual(info["one_selected_energy"], float(np.square(common[order]).sum(1).mean()), places=11)
            first[arm] = order[:2].tolist()
        self.assertEqual(first[b.SIGNED], first[b.SIGNED_FROZEN])
        self.assertEqual(first[b.ABSOLUTE], first[b.ABSOLUTE_FROZEN])
        self.assertEqual(set(f._r68["features"]), {"one", "ten", "x"})
        f.p.query = object()
        with self.assertRaises(ValueError):
            b.pick(f, b.SIGNED)

    def test_offline_checks(self):
        group, refs, a, nn, bank = group_case()
        v.validate_run_rows(group, refs, a, nn, bank)
        for field in ("direction_sha", "merger_sha", "full_nn", "one_e_sha", "order_sha",
                      "mean_sq", "one_selected_energy", "proof_sha", "steps", "branch"):
            with self.subTest(field=field):
                other = deepcopy(group)
                other[b.TEN][field] = "0"*64 if isinstance(other[b.TEN][field], str) else 999
                with self.assertRaises(AssertionError):
                    v.validate_run_rows(other, refs, a, nn, bank)
        with self.assertRaises(AssertionError):
            v.validate_run_rows(group, refs, a, nn[:, ::-1], bank)
        refs[v.PARENT]["branch"] = refs[v.ONE]["branch"] = "H"
        del refs[v.ONE]["full_nn"]
        v.validate_run_rows(group, refs, a, nn, bank)

    def test_reject(self):
        a, gram = np.ones(4, np.float32), np.eye(4, dtype=np.float32)
        for k in (0, 5, True):
            with self.assertRaises(ValueError):
                b.select(a, gram, k, b.SIGNED)
        for x, g in ((a-2, gram), (a, gram[:, :3]), (a.astype(float), gram), (a, gram.astype(float)),
                     (np.full_like(a, np.nan), gram), (a, np.full_like(gram, np.inf))):
            with self.assertRaises(ValueError):
                b.select(x, g, 1, b.SIGNED)
        with self.assertRaises(KeyError):
            b.needs("other")


if __name__ == "__main__":
    unittest.main()
