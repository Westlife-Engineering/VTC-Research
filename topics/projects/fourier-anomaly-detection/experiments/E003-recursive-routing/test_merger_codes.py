"""Synthetic CPU checks for the R79 row codecs. No run data or GPU required."""
import hashlib
import json
import unittest

import numpy as np
import torch

import merger_codes as mc


def dense_table():
    # Independent Sylvester matrix. Only used by the tiny synthetic oracle.
    h = np.ones((1, 1), dtype=np.float64)
    for _ in range(9):
        h = np.block([[h, h], [h, -h]])
    rng = np.random.Generator(np.random.PCG64(42))
    perm = rng.permutation(3584)
    signs = 2*rng.integers(0, 2, 3584, dtype=np.int8)-1
    return h, perm, signs


def unpack_numpy(data, b):
    if b == 8:
        return data.astype(np.int16)
    u = np.empty((len(data), 3584), dtype=np.int16)
    u[:, ::2] = data % 16
    u[:, 1::2] = data // 16
    return np.where(u >= 8, u-16, u)


def dense_rotate(x, h):
    # Integer test inputs have exact sums in both FP32 and FP64.
    v = x.astype(np.float64).reshape(-1, 512) @ h
    return v.astype(np.float32).reshape(-1, 3584)*np.float32(1/np.sqrt(512))


def sample():
    gen = torch.Generator().manual_seed(324)
    x = torch.randint(-16, 17, (5, 3584), generator=gen).bfloat16()
    x[0].zero_()
    x[1].zero_()
    x[1, 223] = 8
    return x


class MergerCodes(unittest.TestCase):
    def test_dense_reference(self):
        h, perm, signs = dense_table()
        np.testing.assert_array_equal(h @ h.T, np.eye(512)*512)
        raw = sample()
        for mode in mc.MODES:
            with self.subTest(mode=mode):
                packed = mc.encode(raw, mode, chunk=3)
                dec = mc.decode(packed, mode, chunk=2)
                b = int(mode[-1])
                self.assertEqual(packed.dtype, torch.uint8 if b == 4 else torch.int8)
                self.assertEqual(dec.dtype, torch.float32)
                self.assertEqual(packed.nbytes*16, raw.nbytes*b)
                self.assertEqual(tuple(packed.shape), (5, 3584*b//8))
                self.assertTrue(packed.is_contiguous() and dec.is_contiguous())
                q = unpack_numpy(packed.numpy(), b)
                x = raw.float().numpy()
                if mode.startswith("mixed"):
                    x = dense_rotate(x[:, perm]*signs, h)
                peak = np.abs(x).max(1, keepdims=True)
                expected = np.rint((x/np.where(peak == 0, 1, peak))*((1 << (b-1))-1))
                np.testing.assert_array_equal(q, expected)
                inverse = q.astype(np.float32)
                if mode.startswith("mixed"):
                    inverse[:, perm] = dense_rotate(q, h)*signs
                inverse[inverse == 0] = 0
                self.assertEqual(dec.numpy().tobytes(), inverse.tobytes())
                self.assertTrue(torch.equal(mc.encode(raw*8, mode), packed))
                np.testing.assert_array_equal(unpack_numpy(mc.encode(-raw, mode).numpy(), b), -q)

    def test_first_byte_and_rounding(self):
        raw = torch.zeros((1, 3584), dtype=torch.bfloat16)
        raw[0, :6] = torch.tensor([1, -1, .5, -.5, .25, -.25])
        self.assertEqual(mc.encode(raw, "raw4")[0, :3].tolist(), [0x97, 0xc4, 0xe2])
        self.assertEqual(mc.encode(raw, "raw8")[0, :6].tolist(), [127, -127, 64, -64, 32, -32])
        # Both 2.5 and 3.5 are exactly representable after these row divisions.
        raw[0, :6] = torch.tensor([7, -7, 2.5, -2.5, 3.5, -3.5])
        self.assertEqual(mc.decode(mc.encode(raw, "raw4"), "raw4")[0, :6].tolist(),
                         [7, -7, 2, -2, 4, -4])

    def test_receipt_and_block_boundaries(self):
        x = sample()
        # Noncontiguous row-major views must share the same logical SHA.
        raw = x.t().contiguous().t()
        raw_sha = hashlib.sha256(x.view(torch.uint8).numpy().tobytes()).hexdigest()
        self.assertEqual(mc.fingerprint(raw), raw_sha)
        for mode in mc.MODES:
            with self.subTest(mode=mode):
                meta = mc.metadata(mode)
                self.assertEqual(json.loads(json.dumps(meta)), meta)
                self.assertEqual(meta["bits"], int(mode[-1]))
                self.assertEqual(meta["row_bytes"], 3584*meta["bits"]//8)
                packed = mc.encode(raw, mode, chunk=1)
                self.assertTrue(torch.equal(packed, mc.encode(x, mode)))
                receipt = mc.audit(raw, packed, mode, chunk=2)
                self.assertEqual(receipt, json.loads(json.dumps(receipt, allow_nan=False)))
                self.assertEqual(receipt["raw_sha"], raw_sha)
                self.assertEqual(receipt["packed_sha"], hashlib.sha256(packed.numpy().tobytes()).hexdigest())
                self.assertEqual(receipt["bytes"], packed.nbytes)
                decoded = mc.decode(packed.t().contiguous().t(), mode, chunk=4)
                self.assertEqual(receipt["decoded_sha"], mc.fingerprint(decoded))
                self.assertEqual(receipt["zero_rows"], 1)
                self.assertEqual(receipt["cosine_rows"], 4)
                self.assertGreater(receipt["cosine_min"], 0)
                self.assertLessEqual(receipt["cosine_mean"], 1)
                src = raw.double()[1:].numpy()
                rec = decoded.double()[1:].numpy()
                cos = (src*rec).sum(1)/(np.linalg.norm(src, axis=1)*np.linalg.norm(rec, axis=1))
                self.assertAlmostEqual(receipt["cosine_mean"], float(cos.mean()), places=12)
                self.assertAlmostEqual(receipt["cosine_min"], float(cos.min()), places=12)
                with self.assertRaises(ValueError):
                    mc.audit(raw, packed.flip(0), mode)

    def test_zero_and_extreme_scales(self):
        zero = torch.full((2, 3584), -0.0, dtype=torch.bfloat16)
        raw = zero.clone()
        raw[0].fill_(torch.finfo(torch.bfloat16).max)
        raw[1].fill_(torch.finfo(torch.bfloat16).tiny)
        for mode in mc.MODES:
            with self.subTest(mode=mode):
                data = mc.encode(zero, mode)
                audit = mc.audit(zero, data, mode)
                self.assertEqual(audit["zero_rows"], 2)
                self.assertEqual(audit["zero_codes"], zero.numel())
                self.assertIsNone(audit["cosine_mean"])
                self.assertIsNone(audit["cosine_min"])
                self.assertEqual(mc.decode(data, mode).numpy().tobytes(), bytes(zero.numel()*4))
                coded = mc.encode(raw, mode)
                self.assertEqual(mc.audit(raw, coded, mode)["zero_rows"], 0)
                self.assertTrue(bool(torch.isfinite(mc.decode(coded, mode)).all()))

    def test_invalid(self):
        x = sample()
        for bad in (x.float(), x[0], x[:0], x[:, :-1]):
            with self.assertRaises(ValueError):
                mc.encode(bad, "raw4")
        for mode in mc.MODES:
            for value in (float("inf"), float("-inf"), float("nan")):
                bad = x.clone()
                bad[3, 127] = value
                with self.assertRaises(ValueError):
                    mc.encode(bad, mode, chunk=2)
            packed = mc.encode(x, mode)
            for sentinel in ([0x87, 0x78] if mode.endswith("4") else [-128]):
                bad = packed.clone()
                bad[-1, 0] = sentinel
                with self.assertRaises(ValueError):
                    mc.decode(bad, mode, chunk=2)
            bad = torch.zeros_like(packed)
            bad[-1, 2] = 1
            for invalid in (bad, packed[:, :-1], packed.long(), packed[:0]):
                with self.assertRaises(ValueError):
                    mc.decode(invalid, mode)
            with self.assertRaises(ValueError):
                mc.audit(x[1:], packed, mode)
        for chunk in (False, -1, 0, 2.5):
            with self.assertRaises(ValueError):
                mc.encode(x, "raw8", chunk=chunk)
        with self.assertRaises(ValueError):
            mc.encode(x, "mixed3")


if __name__ == "__main__":
    unittest.main()
