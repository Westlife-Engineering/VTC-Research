"""Hand-computable and brute-force checks of the frozen selection signals (CPU)."""
from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
import subprocess
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from e002 import signals
from e002.config import EXP

KERNEL = EXP.parents[2] / "industrial-visual-routing/experiments/E007-native-resolution-routing/e007/kernel.cpp"
FLAGS = ("-std=c++17", "-O3", "-fPIC", "-shared", "-fno-fast-math", "-ffp-contract=off")


def one(index, dim=6):
    vector = torch.zeros(dim)
    vector[index] = 3.0
    return vector


def brute_local(q, r, hw):
    out = torch.zeros(q.size(0), 4)
    for i in range(q.size(0)):
        y, x = divmod(i, hw[1])
        for u in range(4):
            best = -1.0
            for j in range(r.size(0)):
                if max(abs(divmod(j, hw[1])[0] - y), abs(divmod(j, hw[1])[1] - x)) <= 1:
                    for w in range(4):
                        best = max(best, float(F.cosine_similarity(q[i, u], r[j, w], dim=0)))
            out[i, u] = 1 - best
    return out


def brute_merger(zq, zr, hw):
    out = torch.zeros(zq.size(0))
    for i in range(zq.size(0)):
        y, x = divmod(i, hw[1])
        best = -1.0
        for j in range(zr.size(0)):
            if max(abs(divmod(j, hw[1])[0] - y), abs(divmod(j, hw[1])[1] - x)) <= 1:
                best = max(best, float(F.cosine_similarity(zq[i], zr[j], dim=0)))
        out[i] = 1 - best
    return out


class Neighbourhood(unittest.TestCase):
    def test_mask(self):
        near = signals.near_mask((2, 3))
        self.assertEqual(near[0].nonzero().flatten().tolist(), [0, 1, 3, 4])
        self.assertEqual(near[1].nonzero().flatten().tolist(), [0, 1, 2, 3, 4, 5])
        self.assertEqual(near[5].nonzero().flatten().tolist(), [1, 2, 4, 5])
        self.assertTrue(bool((near == near.T).all()))


class LocalDeviation(unittest.TestCase):
    def setUp(self):
        self.r = torch.stack([one(c).expand(4, 6) for c in range(6)])
        self.q = self.r.clone()
        self.q[0] = one(2).expand(4, 6)
        self.q[4] = torch.stack([one(4), one(5), one(0), one(4)])
        self.q[5, 0] = one(0)
        self.dev, self.cell, self.sub, self.dev_sub = signals.local_deviation(self.q, self.r, (2, 3))

    def test_hand(self):
        self.assertEqual(self.dev.tolist()[0], 1.0)
        self.assertEqual(self.dev.tolist()[4], 0.0)
        self.assertEqual(self.dev.tolist()[5], 1.0)
        self.assertEqual(self.cell.tolist()[:2], [0, 1])
        self.assertEqual(self.sub.tolist()[:2], [0, 0])
        self.assertEqual(self.dev_sub[5].tolist(), [1.0, 0.0, 0.0, 0.0])
        self.assertEqual(self.cell[5].item(), 1)

    def test_scale_and_dtype(self):
        scaled = signals.local_deviation(self.q.double() * 7, self.r.double() * 0.3, (2, 3))
        for got, want in zip(scaled, (self.dev, self.cell, self.sub, self.dev_sub)):
            self.assertTrue(torch.allclose(got.float(), want.float(), atol=1e-6))

    def test_brute_force(self):
        torch.manual_seed(42)
        q, r = (torch.randn(12, 4, 9) for _ in (0, 1))
        got = signals.local_deviation(q, r, (3, 4))
        self.assertTrue(torch.allclose(got[3], brute_local(q, r, (3, 4)), atol=2e-6))
        self.assertTrue(torch.allclose(got[0], got[3].amax(-1)))
        self.assertTrue((got[3].argmax(-1) == (got[3] == got[0][:, None]).float().argmax(-1)).all())

    def test_rejects(self):
        with self.assertRaises(ValueError):
            signals.local_deviation(self.q[:5], self.r[:5], (2, 3))
        bad = self.q.clone()
        bad[0, 0, 0] = float("nan")
        with self.assertRaises(ValueError):
            signals.local_deviation(bad, self.r, (2, 3))


class OtherSignals(unittest.TestCase):
    def test_top5_neighbors(self):
        r = torch.stack([one(c, 8).expand(4, 8) for c in range(6)])
        q = r.clone()
        pos, cos = signals.top5_neighbors(q, r, torch.zeros(6, dtype=torch.long))
        for cell in range(6):
            self.assertEqual(sorted(pos[cell, :4].tolist()), [4 * cell + u for u in range(4)])
            self.assertTrue(torch.allclose(cos[cell, :4], torch.ones(4), atol=1e-6))
        self.assertTrue((cos[:, :-1] >= cos[:, 1:] - 1e-7).all())
        with self.assertRaises(ValueError):
            signals.top5_neighbors(q, r, torch.zeros(5, dtype=torch.long))

    def test_concat_deviation(self):
        torch.manual_seed(7)
        q, r = (torch.randn(12, 4, 9) for _ in (0, 1))
        dev = signals.concat_deviation(q, r, (3, 4))
        near = signals.near_mask((3, 4))
        unit = lambda x: F.normalize(x.float(), dim=-1)
        sim = (unit(q).reshape(48, 9) @ unit(r).reshape(48, 9).T).view(12, 4, 12, 4).diagonal(dim1=1, dim2=3).mean(-1)
        want = 1 - sim.masked_fill(~near, -torch.inf).amax(1)
        self.assertTrue(torch.allclose(dev, want, atol=1e-6))
        self.assertTrue((dev >= signals.local_deviation(q, r, (3, 4))[0] - 1e-6).all())

    def test_merger_deviation(self):
        torch.manual_seed(11)
        q, r = (torch.randn(12, 16) for _ in (0, 1))
        self.assertTrue(torch.allclose(signals.merger_deviation(q, r, (3, 4)), brute_merger(q, r, (3, 4)), atol=1e-6))
        self.assertLess(signals.merger_deviation(r, r, (3, 4)).max().item(), 1e-6)
        with self.assertRaises(ValueError):
            signals.merger_deviation(q, r[:5], (3, 4))

    def test_compare_signal(self):
        torch.manual_seed(13)
        paired, self_ = (torch.randn(6, 4, 9) for _ in (0, 1))
        window = torch.randperm(6)
        distance = 1 - F.cosine_similarity(paired.float(), self_.float(), dim=-1)
        dev = signals.compare_signal(paired[window].reshape(24, 9), self_[window].reshape(24, 9), window.argsort())
        self.assertTrue(torch.allclose(dev, distance.amax(-1), atol=1e-6))
        self.assertTrue((dev >= 0).all())
        with self.assertRaises(ValueError):
            signals.compare_signal(paired[window].reshape(24, 9), self_[window].reshape(24, 9)[:, :8], window.argsort())

    def test_topk_stable(self):
        scores = torch.tensor([0.5, 1.0, 1.0, -1.0, 1.0], dtype=torch.float64)
        self.assertEqual(signals.topk_stable(scores, 3), [1, 2, 4])
        self.assertEqual(signals.topk_stable(scores, 5), [1, 2, 4, 0, 3])
        self.assertEqual(signals.topk_stable(scores.float().half().double(), 2), [1, 2])
        for bad, k in ((scores, 0), (scores, 6), (torch.tensor([float("nan"), 1.0]), 1)):
            with self.assertRaises(ValueError):
                signals.topk_stable(bad, k)

    def test_pool_reference(self):
        z = torch.stack([torch.arange(36, dtype=torch.float32), 10 * torch.arange(36, dtype=torch.float32)], 1)
        rows, anchors = signals.pool_reference(z, (6, 6), 2, 2)
        self.assertEqual(anchors.tolist(), [0, 3, 18, 21])
        self.assertTrue(torch.equal(rows, torch.tensor([[7.0, 70.0], [10.0, 100.0], [25.0, 250.0], [28.0, 280.0]])))
        half = signals.pool_reference(z.to(torch.bfloat16), (6, 6), 2, 2)[0]
        self.assertEqual(half.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(half.float(), rows.to(torch.bfloat16).float()))
        full, anchors = signals.pool_reference(torch.randn(576, 8), (24, 24))
        self.assertEqual(anchors.tolist(), [y * 24 + x for y in (0, 6, 12, 18) for x in (0, 6, 12, 18)])
        self.assertEqual(tuple(full.shape), (16, 8))
        with self.assertRaises(ValueError):
            signals.pool_reference(torch.randn(575, 8), (24, 24))

    def test_random_control(self):
        exclude = [3, 70, 200]
        first = signals.random_control("view-1", "mask", 576, exclude, 4)
        second = signals.random_control("view-1", "mask", 576, exclude, 4)
        self.assertEqual(first, second)
        self.assertEqual(first, sorted(first))
        self.assertEqual(len(first), 4)
        self.assertFalse(set(first) & set(exclude))
        draws = [signals.random_control(f"view-{i}", "mask", 576, exclude, 4)[0] for i in range(50)]
        self.assertGreater(len(set(draws)), 40)
        self.assertNotEqual(signals.random_control("view-1", "mask", 576, exclude, 4),
                            signals.random_control("view-1", "other", 576, exclude, 4))
        self.assertEqual(signals.random_control("view-1", "mask", 576, list(range(575)), 1), [575])
        with self.assertRaises(ValueError):
            signals.random_control("view-1", "mask", 576, exclude, 574)


class Diversity(unittest.TestCase):
    def test_hand(self):
        z = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        self.assertEqual(signals.diversity(z, 2), [2, 0])
        self.assertEqual(signals.diversity(z, 3), [2, 0, 1])
        self.assertEqual(signals.diversity(z[:1], 1), [0])
        for bad, k in ((z, 0), (z, 4)):
            with self.assertRaises(ValueError):
                signals.diversity(z, k)

    def test_first_pick_is_most_isolated(self):
        # Nearest-neighbour distances: 0.2, 0.2, 0.4, 1.0. The fourth cell goes first, then the farthest from it.
        z = torch.tensor([[0.0, 1.0], [0.6, 0.8], [1.0, 0.0], [-1.0, 0.0]])
        self.assertEqual(signals.diversity(z, 2), [3, 2])
        self.assertEqual(signals.diversity(z, 4), [3, 2, 0, 1])

    def test_parity_with_legacy_kernel(self):
        run = os.environ.get("E002_RUN")
        gxx = subprocess.run(["which", "g++"], capture_output=True, text=True).stdout.strip()
        if not run or not gxx or not KERNEL.is_file():
            self.skipTest("needs E002_RUN, g++ and the legacy kernel source")
        cache = Path(run) / "tmp" / "lm"
        cache.mkdir(parents=True, exist_ok=True)
        tag = hashlib.sha256(KERNEL.read_bytes() + " ".join(FLAGS).encode()).hexdigest()[:20]
        library = cache / f"e007-select-{tag}.so"
        if not library.is_file():
            subprocess.run([gxx, *FLAGS, str(KERNEL), "-o", str(library)], check=True)
        entry = ctypes.CDLL(str(library)).e007_trajectory
        pointer = ctypes.c_void_p
        entry.argtypes = [ctypes.c_int] * 3 + [pointer] * 4 + [ctypes.c_float, pointer, ctypes.c_int] + [pointer] * 4
        entry.restype = None
        for seed, k in ((0, 8), (1, 72), (2, 576), (3, 72)):
            torch.manual_seed(seed)
            z = torch.randn(576, 96).to(torch.bfloat16).float()
            z[10 : 10 + 12] = z[300]           # exact duplicates create zero-distance ties
            unit = F.normalize(z, dim=-1, eps=1e-8)
            similarity = (unit @ unit.T).numpy()          # every array below must outlive the call
            distance = np.float32(1) - similarity
            order = np.empty(k, dtype=np.int64)
            stats = np.zeros(8, dtype=np.float64)
            zeros = np.zeros(576, dtype=np.float32)
            entry(24, 24, k, distance.ctypes.data, similarity.ctypes.data, zeros.ctypes.data, zeros.ctypes.data,
                  0.0, None, 0, None, None, order.ctypes.data, stats.ctypes.data)
            self.assertEqual(signals.diversity(z, k), order.tolist(), f"seed {seed} k {k}")


if __name__ == "__main__":
    unittest.main()
