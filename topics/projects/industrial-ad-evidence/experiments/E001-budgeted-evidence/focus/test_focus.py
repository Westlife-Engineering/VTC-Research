"""No image manifests or model weights required."""

import unittest

import numpy as np
from PIL import Image
import torch

from focus.patches import project, indices, crop, resample
from focus.context import coordinates, rotate


class WindowTests(unittest.TestCase):
    def test_project(self):
        maps = np.eye(196)
        for width in (4, 8, 12, 16):
            origin, block = project(maps, width)
            self.assertTrue((origin % 4 == 0).all())
            self.assertTrue((block % 4 == 0).all())
            self.assertTrue((origin <= block).all())
            self.assertTrue((block + 4 <= origin + width).all())
            self.assertTrue((origin + width <= 24).all())
            local = indices(origin, width)
            for all_ix, b in zip(local, indices(block, 4)):
                self.assertLess(int(all_ix.max()), 576)
                self.assertEqual(len(set(all_ix)), width**2)
                self.assertTrue(set(b) <= set(all_ix))

    def test_pixels(self):
        rgb = Image.fromarray(np.random.default_rng(32749).integers(0, 256, (672, 672, 3), np.uint8))
        a = np.asarray(rgb)
        np.testing.assert_array_equal(np.asarray(resample(rgb, False)), a)
        y, x = 4, 12
        np.testing.assert_array_equal(np.asarray(crop(rgb, (y, x), 12)), a[y * 28 : (y + 12) * 28, x * 28 :])

    def test_sparse_context(self):
        for y in range(0, 16, 4):
            for x in range(0, 16, 4):
                local, external, parent = coordinates([y, x], 12)
                high = np.arange(2304).reshape(24, 24, 4)[y : y + 12, x : x + 12]
                actual = high.reshape(3, 4, 3, 4, 4).transpose(0, 2, 1, 3, 4).flatten()
                np.testing.assert_array_equal(local, actual)
                self.assertEqual(len(external), 1728)
                self.assertEqual(len(set(parent)), 588)
                p = parent // 4
                i = p // 14 * 2 + parent % 4 // 2
                j = p % 14 * 2 + parent % 2
                self.assertFalse(
                    (
                        ((2 * i + 1) * 24 >= 56 * y)
                        & ((2 * i + 1) * 24 < 56 * (y + 12))
                        & ((2 * j + 1) * 24 >= 56 * x)
                        & ((2 * j + 1) * 24 < 56 * (x + 12))
                    ).any()
                )

    def test_full_order(self):
        full = np.arange(2304).reshape(6, 4, 6, 4, 4).transpose(0, 2, 1, 3, 4).ravel()
        for y in range(0, 16, 4):
            for x in range(0, 16, 4):
                own, ext, _ = coordinates((y, x), 12)
                rebuilt = np.zeros(2304, dtype=int)
                rebuilt[own] = own
                rebuilt[ext] = ext
                np.testing.assert_array_equal(rebuilt[full], full)
                np.testing.assert_array_equal(full[np.isin(full, own)], own)
                a = indices(np.array([y, x]), 12)
                np.testing.assert_array_equal(
                    np.sort(own), np.sort((a[:, None] * 4 + np.arange(4)).flatten())
                )

    def test_restored_positions(self):
        from focus.exterior import fill

        x = np.arange(3 * 576).reshape(3, -1)
        g = indices(np.array([[0, 0], [4, 8], [12, 12]]), 12)
        z, idx = fill(x, -np.ones_like(g), g)
        self.assertTrue(np.array_equal(x, np.arange(3 * 576).reshape(3, -1)))
        self.assertTrue(np.array_equal(idx[2], np.arange(576)))
        for i in range(3):
            self.assertTrue((z[i, g[i]] == -1).all())
            z[i, g[i]] = x[i, g[i]]
        np.testing.assert_array_equal(x, z)

    def test_amplitude(self):
        from focus.amplitude import stats

        arr = np.ones((1, 4, 4))
        arr[0, 0] = [1, 2, 2, 1]
        arr[0, 3] = [2, 2, 1, 1]
        angle = np.zeros((1, 6, 4))
        angle[0, 3] = [0.5, 0.3, 0, 0.8]
        out = stats(arr, angle, np.array([[1.0]]), 3)
        self.assertEqual(out["severe"], 3)
        self.assertEqual(out["both"]["severe_at_flip"], 1)
        for name in ("low", "up", "high", "down"):
            self.assertEqual(out["thresholds"]["10"][name]["patches"], 1)

    def test_attribution(self):
        from focus.path_effect import attribute

        a, b, c, d = np.indices((3, 3, 3, 3)).reshape(4, -1)
        init, _, _, fin, v, w = attribute(a, b, c, d)
        np.testing.assert_array_equal(init + v + w, fin)
        self.assertTrue((v[a == b] == 0).all())
        self.assertTrue((w[c == d] == 0).all())
        *_, back1, back2 = attribute(b, a, d, c)
        np.testing.assert_array_equal(v, -back1)
        np.testing.assert_array_equal(w, -back2)

    def test_rotation(self):
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_rotary_pos_emb_vision

        rng = torch.Generator().manual_seed(32749)
        x = torch.randn((64, 16, 80), generator=rng).half()
        theta = torch.rand((64, 80), generator=rng)
        truth = apply_rotary_pos_emb_vision(x, x, theta.cos(), theta.sin())[0]
        self.assertTrue(torch.equal(rotate(x, theta.cos()[:, None], theta.sin()[:, None]), truth))


if __name__ == "__main__":
    unittest.main()
