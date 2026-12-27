"""CPU invariants, with synthetic data only. No model weights or image manifests."""

import unittest
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from synth.attribute import marginal, value
from synth.blocked import BlockBank
from synth.cascade import shuffled
from synth.equal_fpr import operating_point
from synth.fit_gate import features
from synth.proposal import edit_at, intervention
from synth.spatial import overlap, rerank
from synth.teacher_gate import native
from vision import prefix
from vision.grid import neighbors


class Intervention(unittest.TestCase):
    def test_seed_and_roles(self):
        base = Image.new("RGB", (672, 672), (125,) * 3)
        for part in ("train", "val", "test"):
            row = dict(id="check", part=part)
            for t in (1, 6):
                ims, meta = edit_at(row, base, t)
                self.assertEqual(meta, edit_at(row, base, t)[1])
                self.assertEqual(meta["family"], "ring" if t == 6 and part == "test" else "scratch")
                a, b = intervention(meta)
                self.assertEqual(len(set(a) ^ set(b)), 2)
                self.assertEqual(len(set(a)), 144)
                self.assertEqual(len(set(b)), 144)
                np.testing.assert_array_equal(ims[1], native(base, ims)[1])

    def test_additive(self):
        for s in np.random.default_rng(24).integers(-2, 3, size=(60, 3, 2)):
            low, high = value(s[:, 0]), value(s[:, 1])
            np.testing.assert_allclose(
                marginal(s).sum(0), [high - low, int(high > 0) - int(low > 0)], atol=1e-12
            )
            np.testing.assert_allclose(marginal(s), -marginal(s[:, ::-1]), atol=1e-12)


class Retrieval(unittest.TestCase):
    def test_mask(self):
        torch.manual_seed(1)
        for g, tile in ((6, 1), (6, 2), (6, 3), (14, 7), (24, 4)):
            n = g * g
            x = torch.randn(n, 4, 16)
            refs = F.normalize(torch.randn(2, n, 4, 16), dim=-1)
            bank = BlockBank(refs, tile)
            old = prefix.visual_map(x, refs.view(2, -1, 16), neighbors(g * 28, "cpu"))
            torch.testing.assert_close(bank(x), old, rtol=0, atol=2e-6)

    def test_overlaps(self):
        a = overlap(14, 24)
        np.testing.assert_allclose(a, a[::-1, ::-1])
        x = np.random.default_rng(123).normal(size=(5, 196))
        result = (a @ x.reshape(-1, 14, 14) @ a.T).reshape(-1, 576)
        np.testing.assert_allclose(result.mean(1), x.mean(1))
        other = rerank(result, np.roll(np.arange(5), 1))
        np.testing.assert_array_equal(np.sort(result, axis=1), np.sort(other, axis=1))


class Policies(unittest.TestCase):
    def test_features(self):
        m = np.random.default_rng(65).normal(size=(9, 3, 196))
        z = features(m)
        self.assertEqual(z.shape, (9, 3, 24))
        np.testing.assert_array_equal(z.reshape(-1, 24), features(m.reshape(-1, 196)))
        np.testing.assert_array_equal(z[..., 0], m.max(axis=-1))

    def test_threshold_ties(self):
        neg = np.array([[1.0, 1.0, 1.0]])
        pos = np.array([[0.0, 1.0, 2.0]])
        np.testing.assert_allclose(operating_point(neg, pos), [(0.05 + 1) / 3])

    def test_shuffle_fixed(self):
        g = dict(
            nfit=16,
            ix=np.array([16]),
            pos=np.array([16]),
            neg=np.array([17]),
            tiny=np.ones(18, dtype=bool),
            close=np.array([True]),
        )
        plan = np.ones(19, bool)
        v = np.arange(19, dtype=float)
        stats = shuffled(plan, v, v, g, 18, True)
        self.assertEqual(stats["shuffle_micro"], 1)
        self.assertEqual(stats["shuffle_fp"], 1)
        self.assertEqual(stats["refit_micro"], 1)
        self.assertEqual(stats["refit_fp"], 1)
        self.assertEqual(stats["shuffle_win"], 0)


class Mechanism(unittest.TestCase):
    def test_order_effects(self):
        from synth.mechanism import decomposition

        first = np.r_[np.arange(16), 13, 14, 15, 16]
        new = np.r_[np.arange(16) - 3, 13, 17, 12, 16]
        effect = decomposition(first, new, new, np.arange(16, 20))
        self.assertEqual(effect["original"], 1)
        self.assertEqual(effect["actual"], 3)
        self.assertEqual(effect["signal"] + effect["threshold"], 2)
        self.assertEqual(effect["up"] - effect["down"], 2)

    def test_independent_delete(self):
        from synth.refit import exact

        result = exact([[1, 1, 2], [-2, -1, -1]])
        self.assertEqual(result["minimum"], -1)
        self.assertEqual(result["maximum"], 1)
        self.assertEqual(result["frequency"], [2, 5, 2])

    def test_budget(self):
        from synth.score_gate import schedule

        rank = np.arange(36, dtype=float)
        reference = (rank % 7) == 0
        fixed, matched, cut = schedule(rank, reference, [str(i) for i in rank], 26)
        self.assertEqual(cut, 12.5)
        self.assertTrue(np.array_equal(fixed, rank > cut))
        for section in (slice(None, 16), slice(16, 26), slice(26, None)):
            self.assertEqual(matched[section].sum(), reference[section].sum())

    def test_normal_only(self):
        from synth.refit import schedules

        raw = np.arange(32, dtype=float)
        second = raw[::-1]
        for v in (raw, raw * 8 + 27):
            old = schedules(v, second, np.arange(16))
            other = v.copy()
            other[20:] *= 100
            new = schedules(other, second, np.arange(16))
            for arm in old:
                for j in range(3):
                    np.testing.assert_array_equal(old[arm][j][:20], new[arm][j][:20])


if __name__ == "__main__":
    unittest.main()
