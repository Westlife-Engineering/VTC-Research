import math
from types import SimpleNamespace
import unittest

import torch
from torch import nn
from lt.host import Host

import position


class PositionTests(unittest.TestCase):
    def pack(self, indices):
        host = Host.__new__(Host)
        host.device = torch.device("cpu")
        host.n = 256
        ids = torch.arange(521)
        coords = torch.arange(len(ids)).repeat(3, 1)
        for start in (3, 261):
            cells = torch.arange(host.n)
            coords[:, start:start + host.n] = torch.stack(
                (start + torch.zeros_like(cells), start + cells // 16, start + cells % 16)
            )
        spans = ((0, 3), (259, 261), (517, 521))
        host.text = SimpleNamespace(encode=lambda *_: (ids, coords, spans, [1, 2], None))
        tokens = nn.Embedding(len(ids), 3584, dtype=torch.bfloat16)
        host.model = SimpleNamespace(get_input_embeddings=lambda: tokens)
        support = torch.arange(0, 256, 16)
        slots = [{"z": torch.zeros(len(idx), 3584, dtype=torch.bfloat16), "idx": idx}
                 for idx in (support, indices)]
        return host.pack(slots, {"prompt": "", "letters": ("A", "B")})

    def test_p0_shift_and_scale_preserve_input_and_expected_slices(self):
        indices = torch.tensor([19, 20, 31, 47, 143, 223, 255])
        _, original, _, vis = self.pack(indices)
        snapshot = original.clone()
        start, end = vis[-1]
        p0 = position.intervene(original, start, indices, "p0")
        self.assertTrue(torch.equal(p0, original))
        self.assertNotEqual(p0.data_ptr(), original.data_ptr())
        shifted = position.intervene(original, start, indices, "shift")
        self.assertTrue(torch.equal(shifted[:, :start - 1], original[:, :start - 1]))
        self.assertTrue(torch.equal(shifted[:, start - 1:], original[:, start - 1:] + 2))
        scaled = position.intervene(original, start, indices, "scale")
        local = torch.stack((indices // 16, indices % 16))
        expected = torch.floor(0.75 * (local.float() - 7.5) + 8).long()
        self.assertTrue(torch.equal(scaled[1:, start:end], 261 + expected))
        self.assertTrue(torch.equal(scaled[:, :start], original[:, :start]))
        self.assertTrue(torch.equal(scaled[:, end:], original[:, end:]))
        self.assertTrue(torch.equal(scaled[0], original[0]))
        self.assertTrue(torch.equal(original, snapshot))

    def test_full_grid_scale_collisions_and_offsets(self):
        indices = torch.arange(256)
        _, original, _, vis = self.pack(indices)
        start, end = vis[-1]
        scaled = position.intervene(original, start, indices, "scale")
        grid = scaled[1:, start:end].T
        self.assertEqual(grid.unique(dim=0).size(0), 12 * 12)
        self.assertTrue(torch.equal(grid.amin(0), torch.full((2,), 263)))
        self.assertTrue(torch.equal(grid.amax(0), torch.full((2,), 274)))

    def test_p2_zero_head_identity_and_trainable_gradient(self):
        indices = torch.tensor([0, 3, 9, 17, 34, 65, 123, 255])
        rng = torch.Generator().manual_seed(17)
        adapted = torch.randn((len(indices), 3584), generator=rng).bfloat16()
        head = position.P2()
        target = torch.randn(adapted.shape, generator=rng)
        optimizer = torch.optim.SGD(head.parameters(), lr=0.1)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            zero = head(adapted, indices)
        self.assertEqual(zero.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(zero, adapted))
        (zero.float() * target).mean().backward()
        self.assertTrue(torch.isfinite(head.projection.weight.grad).all())
        self.assertGreater(head.projection.weight.grad.abs().sum().item(), 0)
        self.assertEqual(head.alpha.grad.item(), 0.0)
        optimizer.step()
        optimizer.zero_grad()
        changed = head(adapted, indices)
        self.assertFalse(torch.equal(adapted, changed))
        (changed.float() * target).mean().backward()
        self.assertTrue(torch.isfinite(head.alpha.grad))
        self.assertNotEqual(head.alpha.grad.item(), 0.0)

    def test_p2_uses_row_and_column_fourier_features(self):
        indices = torch.tensor([0, 15, 24, 255])
        head = position.P2()
        with torch.no_grad():
            head.projection.weight[:16].copy_(torch.eye(16))
            head.alpha.fill_(1)
        adapted = torch.zeros(len(indices), 3584, dtype=torch.bfloat16)
        expected = []
        for idx in indices.tolist():
            row, col = divmod(idx, 16)
            phases = [math.pi * 2**k * coord / 15 for coord in (row, col) for k in range(4)]
            expected.append([value for phase in phases for value in (math.sin(phase), math.cos(phase))])
        result = head(adapted, indices)
        torch.testing.assert_close(result[:, :16].float(), torch.tensor(expected),
                                   atol=0.002, rtol=0.002)
        self.assertEqual(result[:, 16:].count_nonzero().item(), 0)
