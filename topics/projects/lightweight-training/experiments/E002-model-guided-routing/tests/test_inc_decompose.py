"""CPU tests for D6.5 using explicit packed column lists and FP64 probabilities."""
import unittest

import torch

from e002.inc_decompose import ARMS, METRICS, decompose


def oracle(q, k, v, groups, scale):
    # Compute each reader separately. No shared mask or grouped logsumexp.
    k = k.double()[0].repeat_interleave(groups, 0)
    v = v.double()[0].repeat_interleave(groups, 0)
    s = [15 + 24 * i + j for i in range(0, 24, 3) for j in range(0, 24, 3)]
    e = sorted(set(range(15, 591)) - set(s))
    rows = []
    for i in range(24):
        logits = torch.einsum("hd,hkd->hk", q.double()[0, :, i + 2], k) * scale
        other = list(range(15)) + list(range(591, 594 + i))
        def weights(indices):
            return logits[:, indices].softmax(-1)
        def value(indices):
            return torch.einsum("hk,hkd->hd", weights(indices), v[:, indices])
        pf = weights(s + e + other)[:, :576].sum(1, True)
        ps = weights(s + other)[:, :64].sum(1, True)
        alpha = weights(s + e)[:, :64].sum(1, True)
        rows.append((ps, pf, alpha, value(s), value(e), value(other)))
    ps, pf, a, us, ue, w = [torch.stack(col) for col in zip(*rows)]
    uf = a * us + (1 - a) * ue
    shifted = ue[[(i - 7) % 24 for i in range(24)]]
    same_length = shifted * ue.norm(dim=-1, keepdim=True) / shifted.norm(dim=-1, keepdim=True)
    p9 = 9 * ps / (1 + 8 * ps)
    results = {}
    for arm in ARMS:
        p = dict(SS=ps, SF=ps, odds9=p9).get(arm, pf)
        u = dict(SS=us, FS=us, odds9=us, roll=a * us + (1-a) * shifted,
                 norm=a * us + (1-a) * same_length).get(arm, uf)
        results[arm] = ((p * u + (1-p) * w).unsqueeze(0), p.mean(), a.mean())
    return results


class TestDecompose(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(20261229)
        self.q = torch.randn(1, 4, 65, 8, generator=g)
        self.k, self.v = torch.randn(2, 1, 2, 656, 8, generator=g)

    def run_arm(self, arm, scale=.43):
        out, metrics = decompose(arm, self.q, self.k, self.v, 2, scale)
        self.assertEqual(out.shape, (1, 24, 4, 8))
        self.assertEqual(out.dtype, self.q.dtype)
        self.assertTrue(out.is_contiguous() and out.isfinite().all())
        self.assertTrue(metrics.isfinite().all())
        self.assertEqual(metrics.shape, (len(METRICS),))
        self.assertEqual(metrics.dtype, torch.float32)
        m = dict(zip(METRICS, metrics.tolist()))
        self.assertEqual(m["mask_err"], 0)
        self.assertLess(m["mass_err"], 2e-5)
        self.assertLess(m["direct_err"], 1e-4)
        self.assertLess(m["norm_err"], 1e-5)
        self.assertLess(m["uF_err"], 1e-4)
        return out, m

    def test_all_against_double(self):
        original = [x.clone() for x in (self.q, self.k, self.v)]
        for arm, (ref, p, alpha) in oracle(*original, 2, .43).items():
            out, m = self.run_arm(arm)
            torch.testing.assert_close(out.double(), ref, atol=2e-6, rtol=1e-5)
            self.assertAlmostEqual(m["alpha"], alpha.item(), 6)
            self.assertAlmostEqual(m["p"], p.item(), 6)
            self.assertEqual(m["changed_S"] == 0, arm == "SS")
            self.assertEqual(m["changed_F"] == 0, arm == "FF")
        for x, y in zip(original, (self.q, self.k, self.v)):
            self.assertTrue(torch.equal(x, y))

    def test_causality_bf16(self):
        self.q, self.k, self.v = (x.bfloat16() for x in (self.q, self.k, self.v))
        old = {a:self.run_arm(a, None)[0] for a in ARMS}
        self.v[:, :, 600:] += 100
        for a in ARMS:
            new, m = self.run_arm(a, None)
            self.assertTrue(torch.equal(old[a][:, :7], new[:, :7]))
            self.assertFalse(torch.equal(old[a][:, 7], new[:, 7]))
            self.assertGreater(m["cast_err"], 0)

    def test_zero_and_saturation(self):
        self.q.fill_(1)
        self.k.fill_(-100)
        self.k[:, :, 15:591] = 100
        self.v[:, :, 15:591].zero_()
        for a in ARMS:
            out, m = self.run_arm(a)
            self.assertEqual(m["tiny"], 1)
            self.assertEqual(m["sat_high"], 1)
            self.assertAlmostEqual(m["alpha"], 1 / 9, 6)
            self.assertFalse(out.any())
        self.k.neg_()
        for a in ARMS:
            _, m = self.run_arm(a)
            self.assertEqual(m["sat_low"], 1)

    def test_uniform_odds_identity(self):
        self.k.zero_()
        self.v[:, :, 15:591].fill_(1.)
        x, _ = self.run_arm("FF")
        for a in ("roll", "norm", "odds9"):
            y, _ = self.run_arm(a)
            # FP32 summing 576 equal entries differs from summing 64.
            torch.testing.assert_close(x, y, atol=1e-5, rtol=0)


if __name__ == "__main__":
    unittest.main()
