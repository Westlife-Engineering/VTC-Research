"""R122 synthetic CPU tests. No checkpoints, references, files or accelerator."""
from contextlib import nullcontext
from copy import deepcopy
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

import resolution_bank as rb


def _rows(n=12, product="toothbrush"):
    return [dict(id=f"fake-{i}", group_id=f"fake-group-{i}", source="MVTec", dataset="MVTec",
                 category=product, product=product, sha256=f"{i:064x}", pixel_sha=f"{i+10:064x}",
                 split="train", role="support", official="train", label=0, revision="test")
            for i in range(n)]


def _rows_bf16(gen, *shape):
    return torch.from_numpy(gen.normal(size=shape)).bfloat16()


def _loo_numpy(q, b):
    """Direct double-precision oracle, no chunks, whole image removed before search."""
    def normalized(x):
        v = x.double().numpy()
        return v / np.maximum(1.e-8, np.linalg.norm(v, axis=-1, keepdims=True))
    q, b = normalized(q), normalized(b)
    n, cells, width = b.shape
    out = []
    for i, image in enumerate(q):
        available = b[np.arange(n) != i].reshape(-1, width)
        dist = 1. - np.clip(image @ available.T, -1., 1.)
        out.append(dist.min(axis=1).reshape(cells, -1).max(axis=1))
    return np.array(out)


class ResolutionBankTest(unittest.TestCase):
    def test_irregular_windows_and_actual_patch_gather(self):
        order = [22*y+x for v in range(0, 22, 4) for u in range(0, 22, 4)
                 for y in range(v, min(v+4, 22)) for x in range(u, min(u+4, 22))]
        self.assertEqual(order[-4:], [460, 461, 482, 483])
        inverse = rb._inverse(22)
        self.assertEqual(inverse.tolist(), np.argsort(order).tolist())
        self.assertEqual((rb.EDGE, rb.SIDE, rb.CELLS), (616, 22, 484))
        # Encode (row, column, corner) separately so BF16 is exact.
        block = torch.zeros((484, 4, 1280), dtype=torch.bfloat16)
        block[:, :, 0] = (torch.tensor(order) // 22)[:, None]
        block[:, :, 1] = (torch.tensor(order) % 22)[:, None]
        block[:, :, 2] = torch.arange(4)
        result = rb._raster(block.flatten(0, 1), inverse)
        self.assertEqual(result[:, :3].tolist(),
                         [[i//22, i%22, c] for i in range(484) for c in range(4)])
        with self.assertRaises(ValueError):
            rb._raster(block.flatten(0, 1)[:-1], inverse)

    def test_preparation_and_window_merger_witness(self):
        merger = torch.nn.Identity()
        host = SimpleNamespace(vi=SimpleNamespace(merger=merger),
                               options=lambda _p, _labels: [9454, 2753])
        inv = rb._inverse(22)
        seq = torch.zeros((484, 3584), dtype=torch.bfloat16)
        seq[:, 0] = torch.arange(484) % 22
        seq[:, 1] = torch.arange(484) // 22
        block = torch.zeros((4*484, 1280), dtype=torch.bfloat16)
        expected = seq[inv]
        hidden = torch.zeros((1, 521, 3584), dtype=torch.bfloat16)
        hidden[0, 8:492] = expected
        p = SimpleNamespace(query=expected, shape=(22, 22), grid=[[1, 44, 44]], ref_n=0,
                            inverse=inv, hidden=hidden, qpos=torch.arange(8, 492),
                            inputs=torch.zeros((1, 521), dtype=torch.long),
                            pos=torch.zeros((3, 1, 521), dtype=torch.long),
                            blocks={t: block for t in (8, 16, 24)})
        def prepare(owner, image, taps, *, edge, check):
            self.assertIs(owner, host)
            self.assertEqual((image, taps, edge, check), ("rgb", (8, 16, 24), 616, True))
            merger(seq)
            return p
        with patch.object(rb.fe, "prepare", prepare):
            actual, _ = rb._extract(host, "rgb", inv)
            self.assertTrue(torch.equal(actual["merger"], expected))
            p.query = seq
            with self.assertRaises(AssertionError):
                rb._extract(host, "rgb", inv)
        with patch.object(rb.fe, "prepare", side_effect=ValueError), self.assertRaises(ValueError):
            rb._extract(host, "rgb", inv)
        self.assertFalse(merger._forward_hooks)

    def test_typical_not_average_norm_or_last_tie(self):
        a = [[2, 0], [3, 4], [0, 7], [-30, -40]]
        b = [[-1, 0], [1, 0], [2, 0], [3, 0]]
        c = [[-0., 0.], [2, 0], [-8, 0], [0, 9]]
        q = torch.tensor([a+b, c+a], dtype=torch.bfloat16)
        rows, idx = rb._typical(q)
        self.assertEqual(idx.tolist(), [[1, 1], [0, 1]])
        exact = torch.tensor([a[1], b[1], c[0], a[1]], dtype=torch.bfloat16)
        self.assertTrue(torch.equal(rows.view(torch.int16), exact.view(torch.int16)))

    def test_leave_one_and_order_of_reductions(self):
        gen = np.random.default_rng(42)
        n, cells, w = 5, 7, 11
        b = _rows_bf16(gen, n, cells, w)
        b[0, 0].zero_()
        q = _rows_bf16(gen, n, 4*cells, w)
        q[:, ::4] = b.roll(1, dims=1)
        q[:, 1::4] = b.roll(1, dims=0)
        flat = b.flatten(0, 1)
        for queries, result in ((q, rb._layer_loo(q, flat)), (b, rb._merger_loo(flat, cells))):
            expected = _loo_numpy(queries, b)
            for observed in result:
                self.assertEqual(observed.dtype, torch.float32)
                np.testing.assert_allclose(observed.numpy(), expected, rtol=0., atol=1.e-6)
        # One image straddles each of the 2048 and 4608 reference chunk boundaries.
        ids = torch.arange(12).repeat_interleave(484)
        for i in (4, 9):
            self.assertTrue(torch.equal(rb._drop(ids, i, 484), ids[ids != i]))

    def test_gate_precision_and_equal_peaks(self):
        gen = np.random.default_rng(43)
        x = gen.uniform(0., 1., (12, 4, 484)).astype(np.float32)
        x[0] = 0
        x[0, 0, :4] = 1.
        x[0, 1, 2:4] = 2.**-29
        refs = [{} for _ in x]
        report = rb._fit(x, x.copy(), refs)
        self.assertEqual(refs[0]["peak_cells"], [2, 3])
        scaled = []
        for sample in x:
            field = [sum(map(float, col)) for col in sample.T]
            a, b = sorted(field)[-2:]
            scaled.append(8.*a + 8.*b)
        self.assertEqual(report["loo"], [v/8. for v in scaled])
        med = np.median(scaled)
        mad = np.median(np.abs(np.asarray(scaled) - med))
        self.assertEqual(report["cut"] * 8., med + 1.255 * 1.4826 * mad)
        self.assertEqual(report["high"], sum(v >= report["cut"]*8. for v in scaled))
        self.assertEqual(report["checks"]["cut_delta"], 0.)
        other = x.copy()
        other[0, 1, 0] = 1.e-6
        alt = rb._fit(x, other, refs)
        self.assertEqual(alt["cut"], report["cut"])
        self.assertEqual(alt["checks"]["fields"]["layer8"]["changed"], 1)
        other[0, 1, 0] = 1.e-3
        with self.assertRaises(AssertionError):
            rb._fit(x, other, refs)
        with self.assertRaises(AssertionError):
            rb._threshold([1., 1., 1.])

    def test_in_memory_round_trip_and_rejection(self):
        name = "MVTec/toothbrush"
        images = _rows()
        gen = np.random.default_rng(44)
        host = SimpleNamespace(device=torch.device("cpu"))
        def fake(_host, _im, _inv):
            values = {k: _rows_bf16(gen, 4 if k == "merger" else 16, 9) for k in rb.FIELDS}
            return values, dict(visual_hash=rb.runio.sha_tensor(values["merger"]),
                                position_hash="b"*64, input_ids_hash="c"*64)
        with patch.multiple(rb, CELLS=4, SIDE=2, WIDTH={k: 9 for k in rb.FIELDS}, _extract=fake), \
             patch.object(rb.runio, "rgb", nullcontext):
            raw, meta = rb.build(host, name, images)
            decoded = json.loads(json.dumps(meta, allow_nan=False))
            self.assertIs(rb.validate(raw, decoded, name, images), decoded)
            self.assertEqual(decoded["ids"], [r["id"] for r in images])
            self.assertEqual(decoded["n"], 12)
            with self.assertRaises(AssertionError):
                rb.validate(raw, decoded, name, images[::-1])
            with self.assertRaises(AssertionError):
                rb.validate(dict(raw, layer8=raw["layer8"].float()), decoded, name, images)
            # Even replacing the whole-bank hash and re-signing must fail on per-image binding.
            bad = dict(raw, layer24=raw["layer24"].roll(4, 0))
            damaged = deepcopy(decoded)
            damaged["fields"]["layer24"] = rb._field(bad["layer24"])
            damaged["signature"] = rb.digest({k: v for k, v in damaged.items() if k != "signature"})
            with self.assertRaises(AssertionError):
                rb.validate(bad, damaged, name, images)
            damaged = deepcopy(decoded)
            damaged["cut"] += 1.e-6
            damaged["signature"] = rb.digest({k: v for k, v in damaged.items() if k != "signature"})
            with self.assertRaises(AssertionError):
                rb.validate(raw, damaged, name, images)
        self.assertEqual(rb._identity("MVTec/bottle", _rows(32, "bottle"))["n"], 32)
        with self.assertRaises(AssertionError):
            rb._identity(name, images[:-1])
        with self.assertRaises(AssertionError):
            rb._identity(name, [dict(images[0], role="calibration"), *images[1:]])


if __name__ == "__main__":
    unittest.main()
