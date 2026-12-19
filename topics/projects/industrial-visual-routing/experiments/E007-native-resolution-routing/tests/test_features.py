"""CPU checks of the library search: nearest normal rows with their tie rules, leave-image-out
distances, window statistics, the D1 residual and the vision-tower cell order."""
from __future__ import annotations

import unittest

import numpy as np
import torch
from torch.nn import functional as F

from e007 import features

torch.set_num_threads(4)


def unit(rng, rows, dim=16):
    v = rng.normal(size=(rows, dim)).astype(np.float32)
    return torch.from_numpy(v / np.linalg.norm(v, axis=1, keepdims=True))


class Search(unittest.TestCase):
    def test_stable_neighbors_merge_blocks_by_distance_then_reference_order(self):
        rng = np.random.default_rng(0)
        normal = unit(rng, 70)
        normal[40], normal[65] = normal[5], normal[5]  # one distance shared by three references
        x = torch.cat((unit(rng, 20), normal[5:6].repeat(3, 1)))  # the last three rows are reference 5
        a0, values, indices = features.stable_neighbors(x, normal, k=20, block=16)
        dist = torch.cat([1.0 - (x @ b.T).clamp(-1, 1) for b in normal.split(16)], dim=1)
        want = torch.argsort(dist, dim=1, stable=True)[:, :20]
        self.assertTrue(torch.equal(indices, want))
        self.assertEqual(indices[20:, :3].tolist(), [[5, 40, 65]] * 3)
        self.assertTrue(torch.equal(values, dist.gather(1, want)))
        self.assertTrue(torch.equal(a0, values[:, 0]))

    def test_loo_removes_every_row_of_the_probe_image(self):
        rng = np.random.default_rng(1)
        rows, images = 9, 5
        normal = unit(rng, rows * images)
        got = features.loo_distances(normal, rows=rows, block=16)
        for i in range(images):
            others = torch.cat([normal[j * rows:(j + 1) * rows] for j in range(images) if j != i])
            want = 1.0 - (normal[i * rows:(i + 1) * rows] @ others.T).clamp(-1, 1).amax(dim=1)
            self.assertTrue(torch.allclose(got[i], want, atol=2e-7), i)
        with self.assertRaises(AssertionError):
            features.loo_distances(normal[:rows], rows=rows)

    def test_leave_image_out_is_directed_and_takes_the_cell_maximum(self):
        rng = np.random.default_rng(2)
        x = unit(rng, 6 * 12).reshape(6, 12, -1)
        got = features.leave_image_out(x)
        for i in range(6):
            best = torch.stack([(x[i] @ x[j].T).amax(dim=1) for j in range(6) if j != i]).amax(dim=0)
            want = (1 - best.clamp(-1, 1)).reshape(-1, 4).amax(dim=1)
            self.assertTrue(torch.allclose(torch.from_numpy(got[i]), want, atol=2e-7), i)

    def test_local_stats_use_the_clipped_window_and_population_spread(self):
        rng = np.random.default_rng(3)
        loo = torch.from_numpy(rng.random((7, 35), dtype=np.float32))
        for side in (1, 3, 5):
            got = features.local_stats(loo, side, (5, 7))
            x = loo.numpy().reshape(7, 5, 7)
            for y in range(5):
                for i in range(7):
                    r = side // 2
                    v = x[:, max(0, y - r):y + r + 1, max(0, i - r):i + r + 1]
                    self.assertAlmostEqual(float(got[0, y * 7 + i]), v.mean(), places=6)
                    self.assertAlmostEqual(float(got[1, y * 7 + i]), v.std(), places=6)

    def test_residual_profile_subtracts_the_nearest_rows_and_renormalises(self):
        rng = np.random.default_rng(4)
        x, bank = unit(rng, 10), unit(rng, 40)
        indices = torch.stack([torch.from_numpy(rng.permutation(40)[:20]).long() for _ in range(10)])
        distance, sim, fallback = features.residual_profile(x, bank, indices, 10)
        mean = torch.stack([bank[indices[:, j]] for j in range(10)]).mean(dim=0)
        direction = F.normalize(x - mean, dim=-1)
        self.assertTrue(np.allclose(sim, (direction @ direction.T).numpy(), atol=2e-6))
        self.assertTrue(np.allclose(distance, 1.0 - sim, atol=1e-6))
        self.assertTrue(np.allclose(np.linalg.norm(direction.numpy(), axis=1), 1.0, atol=1e-6))
        self.assertEqual(fallback, 0)

    def test_a_zero_residual_falls_back_to_the_row_itself(self):
        rng = np.random.default_rng(5)
        x, bank = unit(rng, 3), unit(rng, 6)
        indices = torch.tensor([[0, 1], [2, 3], [4, 5]])
        bank[0] = bank[1] = x[0]
        _, sim, fallback = features.residual_profile(x, bank, indices, 2)
        self.assertEqual(fallback, 1)
        rows = [x[0]] + [F.normalize(x[j] - bank[indices[j]].mean(dim=0), dim=-1) for j in (1, 2)]
        self.assertTrue(np.allclose(sim[0], (torch.stack(rows) @ x[0][:, None]).numpy()[:, 0], atol=2e-6))

    def test_patch_scores_do_not_depend_on_the_gemm_chunks(self):
        rng = np.random.default_rng(6)
        cells = 16
        q = torch.from_numpy(rng.normal(size=(4 * cells, 12)).astype(np.float32))
        raw = torch.from_numpy(rng.normal(size=(5000, 12)).astype(np.float32)).bfloat16()
        one, ref_one = features.patch_scores(q, raw, cells, images=1, template=True)
        b = F.normalize(raw.float(), dim=-1)
        many, ref_many = features.patch_scores(q, b, cells, images=1, template=True)
        best = (F.normalize(q, dim=-1) @ b.T).amax(dim=1)
        want = (1.0 - best.clamp(-1, 1)).reshape(-1, 4).amax(dim=1)
        self.assertTrue(torch.allclose(one, want, atol=2e-6))
        self.assertTrue(torch.allclose(one, many, atol=2e-6))
        self.assertTrue(torch.allclose(ref_one, ref_many, atol=2e-6))
        self.assertEqual(tuple(ref_one.shape), (cells,))


class CellOrder(unittest.TestCase):
    def test_windows_are_row_major_with_cells_row_major_inside(self):
        for height, width in ((24, 24), (36, 42), (5, 7), (23, 9)):
            got = features.window_cells(height, width)
            self.assertEqual(sorted(got), list(range(height * width)))
            want = []
            for wy in range(0, height, 4):
                for wx in range(0, width, 4):
                    want += [y * width + x for y in range(wy, min(wy + 4, height))
                             for x in range(wx, min(wx + 4, width))]
            self.assertEqual(got, want)
        self.assertEqual(features.window_cells(24, 24),
                         np.arange(576).reshape(6, 4, 6, 4).transpose(0, 2, 1, 3).ravel().tolist())


if __name__ == "__main__":
    unittest.main()
