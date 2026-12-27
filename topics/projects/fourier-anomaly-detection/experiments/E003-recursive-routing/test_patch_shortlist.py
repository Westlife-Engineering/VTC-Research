"""CPU-only synthetic tests for the E003 nominated patch kernels."""
import unittest

import torch

import patch_shortlist as p
from bank.router import _nearest, _similarities
from e007.features import normalize, unit_rows


class PatchShortlist(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        gen = torch.Generator().manual_seed(42)
        cls.q = torch.randn(2304, 1280, dtype=torch.bfloat16, generator=gen)
        cls.ref = torch.randn(2 * 2304, 1280, dtype=torch.bfloat16, generator=gen)
        # Non-contiguous nomination vector with duplicate references, both endpoints.
        indices = torch.randint(0, 1152, (576, 10), generator=gen)
        cls.nn = indices[:, 0]
        cls.nn[:4] = torch.tensor([1151, 0, 575, 1151])

    def test_nearest_stable_and_leave_one_out(self):
        # Last image straddles the original 2048-row boundary.
        gen = torch.Generator().manual_seed(3)
        q = torch.randn(576, 3584, dtype=torch.bfloat16, generator=gen)
        bank = torch.randn(4 * 576, 3584, dtype=torch.bfloat16, generator=gen)
        q[:3] = 0
        q[0, 0], q[1, 1], q[2, 2] = 1, 1, 1
        bank[:, :3] = 0
        bank[1, 0] = 1.0e-9  # higher raw similarity than row 0, equal rounded distance
        bank[1700] = bank[2088] = q[1]
        bank[2047] = bank[2048] = q[2]
        expected, chunks = _similarities(normalize(q), unit_rows(bank))
        truth = _nearest(chunks)[:, 0]
        a, indices = p.nearest(q, bank)
        self.assertTrue(torch.equal(indices, truth))
        self.assertTrue(torch.equal(expected, a))
        self.assertEqual(indices[:3].tolist(), [0, 1700, 2047])
        self.assertEqual((a.dtype, indices.dtype), (torch.float32, torch.long))
        whole = torch.cat(chunks, dim=1)
        for image in (0, 2, 3):
            dist = whole.clone()
            dist[:, image*576:(image+1)*576] = torch.inf
            order = torch.argsort(dist, dim=1, stable=True)
            a, indices = p.nearest(q, bank, exclude_image=image)
            self.assertTrue(torch.equal(indices, order[:, 0]))
            self.assertTrue(torch.equal(a, dist.gather(1, order[:, :1]).flatten()))
            self.assertFalse((indices // 576 == image).any())
            if image == 2:
                self.assertEqual(indices[1].item(), 2088)
            if image == 3:
                self.assertEqual(indices[2].item(), 0)

    def test_roll_multiset_and_row_gather(self):
        before = self.nn.clone()
        results = []
        for mode in ("near", "roll"):
            target = before if mode == "near" else torch.cat([before[288:], before[:288]])
            self.assertTrue(torch.equal(torch.sort(target).values, torch.sort(before).values))
            chosen = self.ref[(target[:, None]*4 + torch.arange(4)).flatten()].view(576, 4, 1280)
            packed = p._gather_host(self.ref.view(-1, 4, 1280), self.nn, mode, pin=False)
            self.assertTrue(packed.is_contiguous() and packed.dtype == torch.bfloat16)
            self.assertTrue(torch.equal(packed, chosen))
            row = normalize(self.q).reshape(576, 4, 1280)
            ref = normalize(chosen)
            expected = (1 - torch.bmm(row, ref.transpose(1, 2)).clamp(-1, 1)).amin(2).amax(1)
            direct = p.distances(self.q, self.ref, self.nn, mode)
            result, info = p.shortlist(self.q, self.ref, self.nn, mode)
            self.assertTrue(torch.equal(result, expected))
            self.assertTrue(torch.equal(result, direct))
            self.assertEqual(info, dict(mode=mode, rows=2304, gathered_bytes=5_898_240,
                                        upload_bytes=0, download_bytes=0))
            self.assertEqual((result.shape, result.dtype), ((576,), torch.float32))
            results.append(result)
        self.assertFalse(torch.equal(*results))
        self.assertTrue(torch.equal(before, self.nn))

    def test_exact_distances(self):
        q = torch.zeros_like(self.q)
        q[:, 0] = 1
        q[0] = -q[0]
        q[4] = 0
        q[4, 1] = 1
        ref = torch.zeros_like(self.q)
        ref[:, 0] = 1
        ids = torch.arange(576)
        result = p.distances(q, ref, ids, "near")
        self.assertEqual(result[:3].tolist(), [2., 1., 0.])
        ref[2] = q[0]  # exact match to the first patch, but in another patch position
        self.assertEqual(p.distances(q, ref, ids, "near")[0].item(), 0.)
        self.assertEqual(p.distances(q, ref, ids, "roll")[0].item(), 2.)
        self.assertEqual(p.distances(q, None, None, "within")[:3].tolist(), [2., 1., 0.])

    def test_within_does_not_touch_references(self):
        class Forbidden:
            def __getattribute__(self, name):
                raise AssertionError("accessed unused reference")
        x = normalize(self.q).reshape(576, 4, 1280)
        expected = torch.stack([1 - (x[:, i] * x[:, j]).sum(1).clamp(-1, 1)
                                for i in range(4) for j in range(i)]).amax(0)
        for ignored in (None, Forbidden()):
            result, info = p.shortlist(self.q, ignored, ignored, "within")
            self.assertTrue(torch.equal(result, p.distances(self.q, ignored, ignored, "within")))
            torch.testing.assert_close(result, expected, rtol=0, atol=2.e-6)
            self.assertEqual(info, dict(mode="within", rows=0, gathered_bytes=0,
                                        upload_bytes=0, download_bytes=0))

    def test_guards(self):
        for fn in (p.distances, p.shortlist):
            for args in ((self.q, self.ref, self.nn, "bad"), (self.q[:-1], None, None, "within"),
                         (self.q.float(), None, None, "within"),
                         (self.q, self.ref[:-1], self.nn, "near"),
                         (self.q, self.ref, self.nn.int(), "roll"),
                         (self.q, self.ref, self.nn[:-1], "near")):
                with self.assertRaises(ValueError):
                    fn(*args)
            for idx in (-1, 1152):
                bad = self.nn.clone()
                bad[0] = idx
                with self.assertRaises((IndexError, RuntimeError, ValueError)):
                    fn(self.q, self.ref, bad, "near")
        merger = torch.zeros((576, 3584), dtype=torch.bfloat16)
        for exclude in (0, 1, -1, True):
            with self.assertRaises(ValueError):
                p.nearest(merger, merger, exclude_image=exclude)


if __name__ == "__main__":
    unittest.main()
