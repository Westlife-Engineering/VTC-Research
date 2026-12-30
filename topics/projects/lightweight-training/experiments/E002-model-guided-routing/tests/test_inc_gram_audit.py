"""CPU synthetic tests for the independent B9 packet and intervention audit."""
import json
import unittest

import torch

from e002.inc_gram_op import encode, decode
from e002.inc_gram_audit import audit


def run(q, s):
    f, d = encode(q, s), encode(q, s, False)
    outputs = {k: decode(f if k in "gh" else d, s, k in "gh", 42 if k in "gd" else 43)[0]
               for k in "gdhe"}
    return f, d, outputs


def flip(packet, i):
    data = bytearray(packet)
    data[i] ^= 1
    return bytes(data)


def axes():
    q = torch.zeros((12, 3584), dtype=torch.bfloat16)
    q[:, 16] = 1
    return q, torch.eye(16, 3584, dtype=torch.bfloat16)


class GramAudit(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(361)
        self.q, self.s = [torch.randn(n, 3584, generator=rng).bfloat16() for n in (12, 16)]
        self.f, self.d, self.arms = run(self.q, self.s)

    def test_actual_packets_and_physical_dose(self):
        result = audit(self.q, self.s, self.f, self.d, self.arms)
        json.dumps(result, allow_nan=False)
        x, support = self.q.double(), self.s.double()
        for k, data in result.items():
            y = self.arms[k].double()
            full = k in "gh"
            self.assertEqual(data["packet_bytes"], 15464 if full else 15200)
            self.assertEqual(data["changed_rows"], 12)
            self.assertEqual(data["pair_changed_rows"], 12)
            self.assertLess(data["mean_rel"], .003)
            self.assertLess(data["expected_gram_max"], .001)
            self.assertLess(data["expected_gram_rel"], .001)
            self.assertLess(data["pair_offdiag_error"], .001)
            self.assertGreater(data["quant_rel"], .001)
            self.assertLess(data["quant_rel"], .003)
            self.assertEqual(data["gram_rel"] < .001, full)
            self.assertAlmostEqual(data["actual_offdiag_rel"], data["target_offdiag_rel"], delta=.001)
            prod = torch.outer(x.norm(dim=1), support.norm(dim=1))
            self.assertAlmostEqual(data["support_dot_max"], float((((y-x) @ support.T) / prod).abs().max()))
            self.assertAlmostEqual(data["angle_mean"], float(torch.acos(torch.cosine_similarity(x, y)).mean()))

    def test_analytic_rank_one_and_diagonal_target(self):
        q, s = axes()
        q[:, 17] = torch.tensor([1., -1.] * 6)
        # G = uu' has norm 12. Equal d=1 fixes G0 = (12/11)H.
        # G0-G has squared norm 144-144/11, QQ' has squared norm 288.
        for data in audit(q, s, *run(q, s)).values():
            self.assertAlmostEqual(data["target_residual_rel"], (10/11)**.5)
            self.assertAlmostEqual(data["target_offdiag_rel"], (5/11)**.5)
            self.assertLess(data["expected_gram_rel"], .001)

    def test_vanishing_dose_is_kept(self):
        q, s = axes()
        for data in audit(q, s, *run(q, s)).values():
            self.assertEqual(data["changed_rows"], 0)
            self.assertEqual(data["pair_changed_rows"], 0)
            self.assertEqual(data["target_residual_rel"], 0)
        # Exact simplex has a large rotation but both targets coincide.
        q[:, 17:29] = 12 * torch.eye(12) - 1
        for data in audit(q, s, *run(q, s)).values():
            self.assertEqual(data["changed_rows"], 12)
            self.assertLess(data["target_offdiag_rel"], 1e-12)
            self.assertLess(data["actual_offdiag_rel"], .001)

    def test_corrupt_wire_even_when_shared(self):
        f, d = self.f, self.d
        for full, diag in ((f[:-1], d), (f, f), (f, d+b"x"), (f, bytearray(d)),
                           (flip(f, 0), d), (flip(f, 0), flip(d, 0)),
                           (flip(f, 14336), flip(d, 14336)),
                           (flip(f, -8), d), (f, flip(d, -4)),
                           (flip(f, -4), flip(d, -4))):
            with self.assertRaises(ValueError):
                audit(self.q, self.s, full, diag, self.arms)

    def test_wrong_seed_or_full_instead_of_diagonal(self):
        for dst, src in ("dg", "eh", "gh", "ed"):
            with self.assertRaisesRegex(ValueError, "seed"):
                audit(self.q, self.s, self.f, self.d, dict(self.arms, **{dst: self.arms[src]}))

    def test_infeasible_control(self):
        q, s = axes()
        q[0, 25], q[1, 25] = 2, -2
        with self.assertRaisesRegex(ValueError, "indefinite"):
            audit(q, s, encode(q, s), encode(q, s, False), self.arms)

    def test_bad_rows_and_keys(self):
        q, s, arms = self.q, self.s, self.arms
        for x, z, outputs in ((q.float(), s, arms), (q[:, :-1], s, arms), (q, s[:-1], arms),
                              (q, s[[0]*16], arms), (q * float("nan"), s, arms),
                              (q, s, dict(arms, a=q)), (q, s, {"g": q}),
                              (q, s, dict(arms, h=q * 0)), (q, s, dict(arms, g=q.float()))):
            with self.assertRaises(ValueError):
                audit(x, z, self.f, self.d, outputs)
