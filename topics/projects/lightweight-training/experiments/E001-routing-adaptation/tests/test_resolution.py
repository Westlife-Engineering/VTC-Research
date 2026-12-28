"""CPU checks for the resolution controls. No model weights or feature cache."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image
import torch

from lt.resolution import (PLANS, HIGH, LOW, UP, Resize, ResolutionHost, packed_positions,
                           pool_groups, window_order)
from lt.routes import Routes, _top
from lt.routes_detail import detail_layout


class ResolutionTest(unittest.TestCase):
    def test_identity_and_controls(self):
        from lt.host import freeze_key
        args = ("view", "a"*64, (16,))
        self.assertEqual(HIGH.key(*args), freeze_key(672, *args))
        self.assertEqual(LOW.key(*args), freeze_key(448, *args))
        self.assertEqual(len({spec.ident(*args) for spec in (LOW, HIGH, UP)}), 3)
        for name, (q, r) in PLANS.items():
            self.assertEqual(q.side, r.side)
            self.assertEqual(q.chain[-1], 448 if name == "base" else 672)
        with self.assertRaises(ValueError):
            Resize(671)
        with self.assertRaises(ValueError):
            Resize(672, via=672)
        with self.assertRaises(ValueError):
            HIGH.rgb(Image.new("RGB", (448, 448)))

    def test_rgb_order_and_no_cache(self):
        host = ResolutionHost(SimpleNamespace(side=672, n=576), "HL")
        row = dict(image="q#Q", image_sha256="Q", supports=["r#R"], support_sha256s=["R"])
        def original(uri):
            im = Image.new("L", (1024, 1024))
            im.putpixel((511 if uri == "r#R" else 700, 512), 255)
            return im
        with patch("lt.data.load_image", side_effect=original):
            ref, q = host.rgb_pair(row)
            self.assertEqual(ref.tobytes(), UP.rgb(original("r#R")).tobytes())
            self.assertNotEqual(ref.tobytes(), HIGH.rgb(original("r#R")).tobytes())
            self.assertEqual(q.tobytes(), HIGH.rgb(original("q#Q")).tobytes())
            with self.assertRaises(ValueError):
                host.rgb_pair(dict(row, image_sha256="wrong"))
        for bad in [dict(cache=True), dict(must_hit=True), dict(slots=[1]), dict(slots=[0, 1])]:
            with self.assertRaises(ValueError):
                host.images(row, **bad)
        with self.assertRaises(ValueError):
            ResolutionHost(SimpleNamespace(side=448, n=256), "LL")

    def test_pool_footprint(self):
        for side, n in [(448, 16), (672, 24)]:
            for k, size in [(16, n//4), (64, n//8)]:
                groups = pool_groups(side, k)
                self.assertEqual(len(groups), k)
                self.assertEqual({len(g) for g in groups}, {size**2})
                self.assertEqual(sorted(i for g in groups for i in g), list(range(n*n)))
            self.assertEqual(sorted(window_order(side)), list(range(n*n)))
        self.assertEqual(window_order(672)[:8], [0, 1, 2, 3, 24, 25, 26, 27])
        with self.assertRaises(ValueError):
            pool_groups(672, 63)

    def test_positions(self):
        bare = [151652, 151655, 151653]*2
        p = packed_positions(bare, [448, 672], [[255], [575]])
        self.assertEqual(p.tolist(), [[0, 1, 17, 18, 19, 43], [0, 16, 17, 18, 42, 43],
                                      [0, 16, 17, 18, 42, 43]])
        for idx in ([[256], [0]], [[1, 1], [0]], [[2, 1], [0]], [[1]], [[0], []]):
            with self.assertRaises(ValueError):
                packed_positions(bare, [448, 672], idx)

    def test_grid_confounds(self):
        with self.assertRaisesRegex(ValueError, "Detail cannot realize"):
            detail_layout([1.]*576, (24, 24), 64)
        for n in (16, 24):
            z = dict(hw=(n, n), z=torch.zeros(n*n, 2))
            routes = Routes(z, [z])
            self.assertEqual(int((~routes.far[n+1]).sum()), 9)
            idx = _top([1.]*(n*n), 64, (n, n))
            self.assertEqual(len({(i//n//2, i%n//2) for i in idx}), 64)
            self.assertEqual(n*n//4-len(idx), 80 if n == 24 else 0)
        with self.assertRaises(ValueError):
            Routes(z, [dict(hw=(16, 16), z=torch.zeros(256, 2))])
