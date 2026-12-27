"""Synthetic CPU equivalence checks. No model, product, cache or sample files."""

from types import SimpleNamespace
import unittest

import torch

from patch_minima import merger, patches, pool, template
from frontend import Fields
from e007.features import normalize, unit_rows


def _raw(n, rows, width):
    rng = torch.Generator(device="cpu").manual_seed(42)
    return torch.randn(n * rows, width, generator=rng).bfloat16()


def _fields(q, ref):
    p = SimpleNamespace(query=q, blocks={16: q}, inverse=None)
    return Fields(p, SimpleNamespace(raw={"merger": ref, "layer16": ref}))


def _oracle(q, ref, block):
    """Materialize the full raw matrix, then split by whole reference images."""
    query = normalize(q)
    normal = unit_rows(ref) if len(q) == 576 else normalize(ref)
    full = torch.cat([query @ b.T for b in normal.split(block)], 1)
    return torch.stack([s.amax(1) for s in full.split(len(q), 1)])


class PatchMinimaTest(unittest.TestCase):
    def same(self, actual, expected):
        self.assertEqual(actual.dtype, torch.float32)
        self.assertEqual(actual.device, expected.device)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_merger(self):
        # Image 3 straddles 2048, image 7 straddles 4096. Probe both halves.
        ref = _raw(8, 576, 3584)
        q = ref[3 * 576:4 * 576].clone()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            x = merger(q, ref)
        self.same(x, _oracle(q, ref, 2048))
        self.assertTrue((x[3] > 1).any())  # roundoff above one must survive
        self.same(pool(x), _fields(q, ref).a)
        ids = [i for i in range(8) if i != 3]
        reduced = ref.view(8, 576, -1)[ids].flatten(0, 1)
        self.same(pool(x, ids), _fields(q, reduced).a)
        self.assertTrue(torch.all(pool(x, ids) > pool(x)))

    def test_patches(self):
        # Pair GEMM followed by a one-image tail. Exclude the whole probe.
        ref = _raw(3, 2304, 1280)
        q = ref[2304:4608].clone()
        x = patches(q, ref)
        self.same(x, _oracle(q, ref, 4608))
        f = _fields(q, ref)
        self.same(pool(x), f.layer(16, template=True))
        self.same(template(x), f.saved["similarity"])
        ids = torch.tensor([2, 0], dtype=torch.int32)
        reduced = ref.view(3, 2304, -1)[ids.long()].flatten(0, 1)
        sub = _fields(q, reduced)
        self.same(pool(x, ids), sub.layer(16, template=True))
        self.same(template(x, 2), sub.saved["similarity"])
        self.assertTrue(torch.all(pool(x, ids) > pool(x)))

    def test_mixed_winners(self):
        x = torch.zeros(2, 2304)
        x[0, :4] = torch.tensor([1.25, -1.5, 0.5, 0.125])
        x[1, :4] = torch.tensor([-1.5, 0.75, -1.5, 0.875])
        # Different subpatches can match different references in the same cell.
        self.assertEqual(pool(x)[0], 0.5)
        self.assertEqual(pool(x, (0,))[0], 2.0)
        self.assertEqual(pool(x, (1,))[0], 2.0)
        self.assertEqual(template(x)[0], 1.0)
        self.assertEqual(template(x, 1)[0], 0.875)
        self.assertTrue(torch.all(pool(x)[1:] == 1))
        self.same(pool(x, (1, 0)), pool(x))

    def test_signed_merger(self):
        x = torch.full((1, 576), -0.75)
        x[0, :2] = torch.tensor([-1.125, 1.125])
        expected = torch.full((576,), 1.75)
        expected[:2] = torch.tensor([2., 0.])
        self.same(pool(x, [0]), expected)
        self.same(pool(x), expected)

    def test_single_negative_reference(self):
        q = torch.zeros(576, 3584, dtype=torch.bfloat16)
        q[:, 0] = 1
        x = merger(q, -q)
        self.same(x, torch.full((1, 576), -1.))
        self.same(pool(x), torch.full((576,), 2.))

    def test_invalid_indices(self):
        x = torch.zeros(3, 2304)
        for ids in ([], [0, 0], [[1]], 1):
            with self.assertRaises(ValueError):
                pool(x, ids)
        for ids in ([1.0], [True], [0, True]):
            with self.assertRaises(TypeError):
                pool(x, ids)
        for i in (-1, 3):
            with self.assertRaises(IndexError):
                pool(x, [i])
            with self.assertRaises(IndexError):
                template(x, i)

    def test_invalid_features(self):
        q = torch.empty(576, 3584, dtype=torch.bfloat16)
        for a, b in ((q[:-1], q), (q, q[:-1]), (q, q[:0]), (q, q[:, :-1])):
            with self.assertRaises(ValueError):
                merger(a, b)
        with self.assertRaises(ValueError):
            patches(q, q)
        with self.assertRaises(TypeError):
            merger(q.float(), q)
        with self.assertRaises(TypeError):
            merger(q, q.float())
        with self.assertRaises(ValueError):
            template(torch.empty(2, 576))
        for bad in (torch.empty(0, 576), torch.empty(2, 575), torch.empty(576)):
            with self.assertRaises(ValueError):
                pool(bad)
        with self.assertRaises(TypeError):
            pool(torch.zeros(2, 576, dtype=torch.bfloat16))


if __name__ == "__main__":
    unittest.main()
