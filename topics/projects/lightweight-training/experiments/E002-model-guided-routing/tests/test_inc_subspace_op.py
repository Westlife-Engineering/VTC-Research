"""B8 synthetic checks, no model or image data."""
import json
import math
import unittest

import torch

from e002.inc_subspace_op import basis, project


def axes(offset=0):
    """16 rows centered at zero spanning 15 coordinate axes."""
    rows = torch.zeros(16, 64, dtype=torch.bfloat16)
    rows[:15, offset:offset+15] = torch.eye(15)
    rows[15, offset:offset+15] = -1
    return rows


class TestSubspace(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(28)
        self.x, self.r, self.s, self.f = [
            torch.randn(n, 128, generator=g).bfloat16() for n in (12, 16, 16, 16)]

    def test_center_and_span(self):
        mu, q, info = basis(self.r)
        self.assertEqual(info["rank"], 15)
        self.assertEqual(q.dtype, torch.float64)
        self.assertEqual(q.shape, (128, 15))
        torch.testing.assert_close(mu, self.r.double().mean(0))
        torch.testing.assert_close(q.T @ q, torch.eye(15, dtype=q.dtype))
        d = self.r.double() - mu
        torch.testing.assert_close((d @ q) @ q.T, d)
        self.assertLess(info["span_error"], 1e-12)
        _, qp, _ = basis(self.r.roll(1, 0))
        torch.testing.assert_close(qp @ qp.T, q @ q.T)

    def test_independent_svd_and_rounded_geometry(self):
        before = [a.clone() for a in (self.x, self.r, self.s, self.f)]
        out, audit = project(self.x, self.r, self.s, self.f)
        json.dumps(audit, allow_nan=False)
        self.assertEqual(len(audit["rows"]), 12)
        self.assertEqual(set(out), set("arpsf"))
        self.assertTrue(torch.equal(out["a"], self.x))
        x = self.x.double()
        norm = x.norm(dim=1, keepdim=True)
        u = x/norm
        for k, rows in zip("rsf", [self.r, self.s, self.f]):
            mean = rows.double().mean(0)
            _, _, vh = torch.linalg.svd(rows.double()-mean, full_matrices=False)
            v = ((x-mean) @ vh[:15].T) @ vh[:15]
            tangent = -v + (v*u).sum(1, keepdim=True)*u
            if k == "r":
                y = x-v
                expected = y/y.norm(dim=1, keepdim=True)
                self.assertTrue(torch.equal((expected*norm).bfloat16(), out["r"]))
                mirror = 2*(expected*u).sum(1, keepdim=True)*u-expected
                self.assertTrue(torch.equal((mirror*norm).bfloat16(), out["p"]))
            cos = torch.nn.functional.cosine_similarity(out[k].double()-
                    (out[k].double()*u).sum(1, keepdim=True)*u, tangent)
            self.assertTrue((cos > .999).all())
            ratio = v.square().sum(1)/(x-mean).square().sum(1)
            for i, item in enumerate(audit["rows"]):
                self.assertAlmostEqual(item["share"][k], float(ratio[i]), places=12)
        for k, y in out.items():
            self.assertEqual(y.dtype, torch.bfloat16)
            angle = torch.acos(torch.nn.functional.cosine_similarity(x, y.double()).clamp(-1, 1))
            for i, item in enumerate(audit["rows"]):
                self.assertTrue(item["valid"][k])
                self.assertEqual(item["changed"][k], k != "a")
                self.assertAlmostEqual(item["angle"][k], float(angle[i]), places=6)
                self.assertLess(abs(item["angle"][k]-(0 if k == "a" else item["theta"])), .003)
                self.assertLess(item["norm_error"][k], .003)
                self.assertLess(item["actual_cos"]["rp"], -.999)
        for actual, old in zip((self.x, self.r, self.s, self.f), before):
            self.assertTrue(torch.equal(actual, old))

    def test_reference_only_replay(self):
        raw, evidence = project(self.x, self.r)
        self.assertEqual(set(raw), set("arp"))
        for s, f in ((self.r, self.r), (self.f, self.s), (None, self.s)):
            out, audit = project(self.x, self.r, s, f)
            for key in raw:
                self.assertTrue(torch.equal(raw[key], out[key]))
            for row, original in zip(audit["rows"], evidence["rows"]):
                self.assertEqual(row["theta"], original["theta"])
        same, audit = project(self.x, self.r, self.r, self.r)
        self.assertTrue(torch.equal(same["s"], same["r"]))
        self.assertAlmostEqual(audit["overlap"]["rs"], 1.)

    def test_degenerate_control_is_local(self):
        x = torch.zeros(12, 64, dtype=torch.bfloat16)
        x[:, [0, 16]] = 1
        out, audit = project(x, axes(), axes(30), axes(15))
        self.assertEqual(audit["overlap"]["rs"], 0.)
        self.assertTrue(torch.equal(out["s"], x))
        self.assertFalse(torch.equal(out["r"], x))
        # Reflection and tangent rotation may round exact zeros differently.
        torch.testing.assert_close(out["p"], out["f"], rtol=0, atol=1e-14)
        for item in audit["rows"]:
            self.assertFalse(item["valid"]["s"])
            self.assertTrue(item["valid"]["r"])
            self.assertAlmostEqual(item["theta"], math.pi/4)
            self.assertIsNone(item["cos"]["rs"])
            self.assertAlmostEqual(item["cos"]["rf"], -1.)
            self.assertAlmostEqual(item["share"]["r"], .5)

    def test_zero_dose_collapsed_and_antipodal(self):
        x = torch.zeros(12, 64, dtype=torch.bfloat16)
        x[:, 0] = 1
        for center, valid, sign in [(x[0], True, 1), (0, False, 1), (-x[0], True, -1)]:
            out, audit = project(x, axes()+center, axes(15), axes(30))
            json.dumps(audit, allow_nan=False)
            for k in "rpsf":
                self.assertTrue(torch.equal(out[k], sign*x))
                for item in audit["rows"]:
                    self.assertEqual(item["valid"][k], valid)
                    self.assertAlmostEqual(item["theta"], math.pi if sign == -1 else 0.)
                    if valid and sign == 1:
                        self.assertIsNone(item["share"]["r"])

    def test_reject_rank_loss_or_invalid_input(self):
        for bad in (self.r.float(), self.r[:-1], self.r[:, :-1], self.r*0, self.r*float("nan")):
            with self.assertRaises(ValueError):
                project(self.x, bad)
        duplicate = self.r.clone()
        duplicate[-1] = duplicate[0]
        with self.assertRaisesRegex(ValueError, "rank"):
            basis(duplicate)
        with self.assertRaises(ValueError):
            project(self.x*0, self.r)
