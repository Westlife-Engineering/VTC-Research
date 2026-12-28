import unittest
from types import SimpleNamespace

import torch

from lt import matched_drift as md


class Drift(unittest.TestCase):
    def setUp(self):
        self.gen = torch.Generator().manual_seed(37)

    def rand(self, *shape):
        return torch.randn(*shape, generator=self.gen, dtype=torch.float64)

    def test_penalized_minimum(self):
        b, x = self.rand(10, 19), self.rand(29, 19)
        lam = md.ridge(b)
        sol = torch.linalg.solve(b @ b.T + lam * torch.eye(len(b), dtype=b.dtype), b @ x.T)
        obj = (x - sol.T @ b).square().sum(1) + lam * sol.square().sum(0)
        torch.testing.assert_close(x.square().sum(1) - 2 * md.discount(x, b, lam), obj)

    def test_degenerate(self):
        b, x = self.rand(17, 7) * 0, self.rand(4, 7)
        self.assertTrue(torch.equal(md.discount(x, b, md.ridge(b)), torch.zeros(4)))
        v = x[0].expand_as(b)
        z = md.discount(x, v, md.ridge(v))
        self.assertTrue((z >= 0).all() and (2 * z <= x.square().sum(1)).all())

    def test_leak_and_controls(self):
        z = md.quadrants("cpu")
        self.assertEqual(z.bincount().tolist(), [64] * 4)
        b, risk, ref = self.rand(256, 39), self.rand(256), self.rand(256, 39)
        for k in range(4):
            test = z == k
            a = md.basis(b, risk, test, ref)
            self.assertEqual([len(x) for x in a.values()], [144,144,1,144,192])
            torch.testing.assert_close(a["channel"] @ a["channel"].T, a["held"] @ a["held"].T)
            c, w, r = b.clone(), risk.clone(), ref.clone()
            c[test] *= -42
            w[test] -= 53
            r[test] = 22
            for name, v in md.basis(c, w, test, r).items():
                self.assertTrue(torch.equal(v, a[name]))
            self.assertTrue(torch.equal(md.basis(-b, -risk, test, ref)["reference"], a["reference"]))

    def test_ties(self):
        b = torch.arange(256.)[:, None]
        q = md.quadrants("cpu") == 1
        a = md.basis(b, b[:,0]*0, q, b)
        self.assertTrue(torch.equal(a["held"], b[~q][:144]))

    def test_exact_repeat(self):
        q = self.rand(256,4,32).bfloat16()
        r = self.rand(256,4,32).bfloat16()
        pair = SimpleNamespace(q={"h16":q}, refs=[{"h16":r}], z=q, n=256, hw=(16,16))
        a, l = md.estimate(pair)
        self.assertEqual(tuple(a), md.ARMS)
        self.assertEqual(len(l), 4)
        self.assertFalse(torch.equal(a["wide"], a["held"]))
        b, k = md.estimate(pair)
        self.assertEqual(l, k)
        self.assertTrue(all(torch.equal(a[n], b[n]) for n in a))
