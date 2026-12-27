"""Unverified CPU fixtures. No real inputs, model, runtime setup or study registration."""
from copy import deepcopy
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

import mosaic_cues as c
import mosaic_cue_study as d


class TestMosaic(unittest.TestCase):
    def test_flat_and_shift_ties(self):
        rgb = Image.new("RGB", (99, 72), (30, 55, 90))
        s = c.cues(rgb)
        self.assertEqual(tuple(s), c.METHODS)
        for m in c.METHODS:
            if m != "uniform":
                self.assertFalse(s[m].any())
            before = np.zeros((12, 12), bool)
            for k in c.BUDGETS:
                fine = c.choose(s, m, k)
                self.assertEqual(fine.dtype, bool)
                self.assertEqual(fine.shape, (12, 12))
                self.assertEqual(fine.sum(), k)
                self.assertFalse((before & ~fine).any())
                before = fine
        for k in c.BUDGETS:
            a = c.choose(s, "residual", k)
            np.testing.assert_array_equal(np.flatnonzero(a), np.arange(k))
            np.testing.assert_array_equal(c.choose(s, "shift", k), np.roll(a, 6, axis=1))
        self.assertEqual(set(np.flatnonzero(c.choose(s, "uniform"))),
                         {12*r+j for r in (1, 4, 7, 10) for j in (1, 4, 7, 10)})
        self.assertEqual(set(np.flatnonzero(c.choose(s, "uniform", 8))),
                         {12*(3*i+1)+3*j+1 for i in range(4) for j in range(4) if (i+j) % 2 == 0})

    def test_hand_peak_and_derivatives(self):
        hi = Image.new("RGB", (672, 672))
        lo = Image.new("RGB", (336, 336))
        hi.putpixel((65, 70), (100, 100, 100))
        s = c.cues((hi, lo))
        for name, value in [("residual", 100/32), ("gradient", 300/32),
                            ("curvature", 600/32), ("local", 100/32),
                            ("contrast", 100*np.sqrt(3135)/3136)]:
            self.assertAlmostEqual(s[name][1, 1], value)
            self.assertEqual(np.count_nonzero(s[name]), 1)
        self.assertFalse(s["chroma"].any())
        hi.paste((200, 0, 0), (0, 0, 33, 1))
        s = c.cues((hi, lo))
        self.assertAlmostEqual(s["residual"][0, 0], 59.8)
        self.assertAlmostEqual(s["chroma"][0, 0], 140.2)
        # The first-difference stencil crosses a cell boundary.
        hi = Image.new("RGB", (672, 672))
        hi.putpixel((56, 24), (80,)*3)
        self.assertEqual(c.cues((hi, lo), "gradient")["gradient"][0, 0], 80/32)

    def test_views_and_partial_evaluation(self):
        a = np.random.default_rng(12).integers(0, 256, (93, 215, 3), dtype=np.uint8)
        rgb = Image.fromarray(a)
        v = c.views(rgb)
        for im, side in zip(v, [672, 336]):
            self.assertEqual(im.tobytes(), rgb.resize((side, side), Image.Resampling.BICUBIC).tobytes())
        all_scores = c.cues(rgb)
        for m in c.METHODS:
            one = c.cues(v, [m])
            self.assertEqual(list(one), [m])
            np.testing.assert_array_equal(all_scores[m], one[m])
        x = np.arange(144, dtype=float).reshape(12, 12)
        x[0, 0] = 100.
        self.assertAlmostEqual(c._local(x)[0, 0], 100/12)
        self.assertAlmostEqual(c._local(x)[1, 1], 13/19)
        self.assertRaises(ValueError, c.cues, v[::-1])
        self.assertRaises(ValueError, c.cues, rgb, ["bad"])
        self.assertRaises(ValueError, c.views, Image.new("L", (2, 2)))
        self.assertRaises(ValueError, c.choose, all_scores, "local", 7)
        self.assertRaises(ValueError, c.choose, {"residual": np.full((12, 12), np.nan)})

    def test_exact_native_pixel_edges(self):
        mask = np.zeros((25, 37), bool)
        mask[2, 3] = True
        expected = np.zeros((12, 12), int)
        expected[:2, :2] = [[1, 11], [11, 121]]
        np.testing.assert_array_equal(d.project(mask, 12), expected.ravel())
        mask[:] = True
        np.testing.assert_array_equal(d.project(mask, 12), np.full(144, 25*37))
        a = np.random.default_rng(7).random((29, 101)) < .12
        np.testing.assert_array_equal(d.project(a, 24).reshape(12, 2, 12, 2).sum((1, 3)).ravel(),
                                      4*d.project(a, 12))

    def test_uniform_expectation_and_inclusive_half(self):
        self.assertEqual(d.null_exact(1, 16), (16/144, 128/144, 16/144))
        self.assertEqual(d.null_exact(144, 8), (1, 0, 0))
        mass = np.zeros(144, int)
        mass[[0, 20]] = 144
        draws = np.stack([np.arange(32), np.arange(32, 64)])
        expected = [[True, False], [True, False], [True, False]]
        np.testing.assert_array_equal(d.random_half(mass, draws), expected)

    @staticmethod
    def _record(folder):
        def save(name, im):
            buf = BytesIO()
            im.save(buf, format="PNG")
            path = folder/name
            path.write_bytes(buf.getvalue())
            return str(path), d._hash(buf.getvalue())
        image = Image.new("RGB", (24, 24))
        p, ph = save("image.png", image)
        mask = Image.new("L", image.size)
        mask.putpixel((0, 0), 255)
        m, mh = save("mask.png", mask)
        target = [[0], [1.]]
        return dict(id="a", group_id="a", dataset="mock", source="mock", role="A",
                    category="p", product="p", image=p, image_path=p, sha256=ph,
                    pixel_sha=d._hash(image.tobytes()), size=[24, 24], mask=m, mask_path=m,
                    annotation_sha256=mh, micro=True, tiny=True, area=1, label=1, gold=1,
                    target=target, components=[dict(grid=target, xywh_area=[0, 0, 1, 1, 1])])

    def test_signed_inputs_and_tables(self):
        with TemporaryDirectory() as name:
            folder = Path(name)
            s = self._record(folder)
            r = d.observe(s)
            d.audit_record(s, r)
            self.assertEqual(r["area144"], [144]+[0]*143)
            self.assertRaises(AssertionError, d.area_map, dict(s, annotation_sha256="bad"))
            self.assertRaises(AssertionError, d.area_map, dict(s, target=[[1], [1.]]))
            self.assertRaises(AssertionError, d.observe, dict(s, role="B"))
            self.assertRaises(AssertionError, d.observe, dict(s, pixel_sha="bad"))
            bad = deepcopy(r)
            bad["order"]["shift"] = bad["order"]["residual"]
            self.assertRaises(AssertionError, d.audit_record, s, bad)
            normal = dict(s, id="b", group_id="b", category="q", product="q", mask=None,
                          mask_path=None, label=0, gold=0, area=0, tiny=False, micro=False,
                          annotation_sha256=d._hash(b"zero:24:24"))
            rr = [r, d.observe(normal)]
            draws = np.stack([np.arange(32), np.arange(32, 64)])
            tables = d._summary(rr, draws)
            d.reconcile(tables, rr)
            for k, table in tables.items():
                d.publish_table(folder/(k+".csv"), table)
            def pick(table, method, product="ALL"):
                return next(x for x in tables[table] if x["size"] == "tiny" and x["scope"] == "all"
                            and x["product"] == product and x["k"] == 16 and
                            x.get("method", x.get("reference")) == method)
            self.assertEqual(pick("coverage", "residual")["complete"], 1)
            self.assertEqual(pick("coverage", "residual", "q")["images"], 0)
            self.assertEqual(pick("pairs", "uniform")["half_gain"], 1)
            self.assertEqual(pick("pairs", "uniform")["in144"], 144)
            self.assertEqual(pick("random", None)["half_mc_se"], .5)
            self.assertTrue(all(x["images"] == 0 for x in tables["leave_product"]
                                if x["excluded"] == "p"))


if __name__ == "__main__":
    unittest.main()
