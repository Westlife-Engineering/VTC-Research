"""CPU-only B9 tests on synthetic rows and independently specified wire bytes."""
import json
import unittest

import numpy as np
import torch

from e002.inc_gram_op import Infeasible, decode, encode


def axes():
    s = torch.eye(16, 3584, dtype=torch.bfloat16)
    q = torch.zeros(12, 3584, dtype=torch.bfloat16)
    q[:, 16] = 1
    return q, s


class TestGram(unittest.TestCase):
    def test_packet_layout_and_hidden_direction_invariance(self):
        q, s = axes()
        p = np.arange(-11, 12, 2, dtype="<f4")[:, None] * np.ones((1, 17), "<f4")
        q[:, :17] += torch.from_numpy(p).bfloat16()
        u = np.arange(-11, 12, 2, dtype="<f4")
        q[:, 19] = torch.from_numpy(u)
        other = q.clone()
        other[:, 19] = 0
        other[:, 27] = -torch.from_numpy(u)
        gram = np.outer(u, u)
        mean = np.zeros(3584, "<f4")
        mean[16] = 1
        for full, size in ((True, 15464), (False, 15200)):
            tail = gram[np.tril_indices(12)] if full else gram.diagonal()
            expected = mean.tobytes() + p.tobytes() + tail.astype("<f4").tobytes()
            packet = encode(q, s, full)
            self.assertIs(type(packet), bytes)
            self.assertEqual(len(packet), size)
            self.assertEqual(packet, expected)
            self.assertEqual(encode(other, s, full), expected)

    def test_analytic_root_and_seed_replay_without_encoder(self):
        # Both packets represent G=144 H, whose principal root is 12 H.
        q, s = axes()
        mean = q[0].float().numpy()
        h = np.eye(12) - 1/12
        for full in (True, False):
            tail = (144*h)[np.tril_indices(12)] if full else np.full(12, 132.)
            # A common offset in each P column must cancel in the receiver.
            packet = np.r_[mean, np.ones(204), tail].astype("<f4").tobytes()
            for seed in (42, 43):
                random = np.random.default_rng(seed).standard_normal((12, 3584))
                random[:, :17] = 0
                z = np.linalg.qr(random.T)[0].T
                expected = torch.from_numpy(mean + (12*h) @ z).bfloat16()
                actual, info = decode(packet, s, full, seed)
                torch.testing.assert_close(actual, expected, rtol=0, atol=1e-12)
                self.assertEqual(info["seed"], seed)
                self.assertEqual(info["bytes"], len(packet))
                self.assertEqual(info["full"], full)

    def test_bf16_geometry_and_determinism(self):
        rng = torch.Generator().manual_seed(918)
        q, s = [torch.randn(n, 3584, generator=rng).bfloat16() for n in (12, 16)]
        x, ref = q.double(), s.double()
        before = (q.clone(), s.clone())
        norm = x.norm(dim=1)
        for full in (True, False):
            packet = encode(q, s, full)
            first = decode(packet, s, full)[0]
            for seed in (42, 43):
                rows, info = decode(packet, s.clone(), full, seed)
                self.assertEqual(torch.equal(rows, first), seed == 42)
                self.assertEqual(rows.dtype, torch.bfloat16)
                self.assertEqual(rows.device.type, "cpu")
                self.assertEqual(rows.shape, q.shape)
                json.dumps(info, allow_nan=False)
                self.assertEqual(info["rank"], 17)
                self.assertLess(info["orth_error"], 1e-12)
                self.assertLess(info["center_error"], 1e-12)
                self.assertLess(info["gram_error"], 1e-8)
                y = rows.double()
                self.assertLess((y-x).mean(0).norm()/x.mean(0).norm(), .003)
                self.assertLess((y.norm(dim=1)/norm - 1).abs().max(), .0005)
                cross = ((y-x) @ ref.T) / torch.outer(norm, ref.norm(dim=1))
                self.assertLess(cross.abs().max(), .0005)
                diff = (y @ y.T - x @ x.T) / torch.outer(norm, norm)
                if full:
                    self.assertLess(diff.abs().max(), .001)
                else:
                    self.assertGreater(diff.abs().max(), .01)
        for old, new in zip(before, (q, s)):
            self.assertTrue(torch.equal(old, new))

    def test_distinct_conditioning_of_diagonal_completion(self):
        q, s = axes()
        q[0, 22], q[1, 22] = 1, -1
        # A genuine centered rank-one Gram can have infeasible G0.
        decode(encode(q, s), s)
        with self.assertRaisesRegex(Infeasible, "non-PSD"):
            decode(encode(q, s, False), s, False)

    def test_scale_relative_psd_boundary(self):
        q, s = axes()
        header = encode(q, s, False)[:-48]
        # d=(1,1,13,...,13) gives a zero eigenvalue along e0-e1.
        for scale in (2.**-40, 1., 2.**40):
            d = np.array([np.nextafter(np.float32(1), np.float32(0))]*2 + [13.]*10)
            packet = header + (scale*d).astype("<f4").tobytes()
            _, info = decode(packet, s, False)
            self.assertLess(info["min_eig"], 0)
            self.assertGreaterEqual(info["min_eig"], -info["psd_tol"])
            d[:2] = .99
            with self.assertRaisesRegex(Infeasible, "non-PSD"):
                decode(header + (scale*d).astype("<f4").tobytes(), s, False)

    def test_zero_residual_and_rank_loss(self):
        q, s = axes()
        for full in (True, False):
            packet = encode(q, s, full)
            out, info = decode(packet, s, full)
            self.assertTrue(torch.equal(q, out))
            self.assertEqual(info["psd_tol"], 0.)
            self.assertEqual(info["gram_error"], 0.)
            with self.assertRaisesRegex(Infeasible, "rank"):
                encode(q*0, s, full)
            with self.assertRaisesRegex(Infeasible, "rank"):
                decode(packet, s*0, full)

    def test_invalid_input_and_packet(self):
        q, s = axes()
        packet = encode(q, s)
        for bad in (q[:-1], q[:, :-1], q.float(), q*float("nan")):
            with self.assertRaises(ValueError):
                encode(bad, s)
        for bad in (packet[:-1], packet + b"X", encode(q, s, False),
                    packet[:-4] + np.array([np.inf], "<f4").tobytes()):
            with self.assertRaises(ValueError):
                decode(bad, s)
        with self.assertRaises(Infeasible):
            decode(packet[:-4] + np.array([-1], "<f4").tobytes(), s)
        with self.assertRaises(ValueError):
            decode(packet, s, seed=None)
