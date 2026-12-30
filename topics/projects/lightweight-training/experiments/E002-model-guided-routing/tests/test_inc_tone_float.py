"""N5 processor checks on synthetic RGB only."""
import json
import unittest

import numpy as np
import torch

from e002 import images, inc_tone as n4, inc_tone_float as n5
from e002.runlog import tensor_digest


class ToneFloat(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(214)
        cls.q = rng.integers(0, 256, (672, 672, 3), dtype=np.uint8)
        cls.r = rng.integers(0, 256, (672, 672, 3), dtype=np.uint8)
        cls.q[:, :, 1] //= 2
        cls.r[:, :, 2] //= 2
        cls.r[:280] = 55
        cls.q[:280] = 55
        cls.Q, cls.R, cls.parent = n4.transform(cls.q, cls.r)
        cls.z = n5.measure(n5.Source(cls.q), n5.Source(cls.r), cls.parent, True)

    def test_replay(self):
        json.dumps(self.z, allow_nan=False)
        self.assertEqual(len(dict(n4.flatten(self.z))), len(list(n4.flatten(self.z))))
        for x, role, uint in ((self.q, "Q", self.Q), (self.r, "R", self.R)):
            for key in "O01":
                px = n5.pixels(x, self.z, role, key)
                self.assertEqual(tensor_digest(px), self.z[role][key]["bf16_sha256"])
                original = n5.pixels(x, self.parent, role, key)
                self.assertTrue(torch.equal(original, px))
                integer = n5.pixels(x, self.z, role, key, rounded=True)
                gold = images.image_processor()(images=[uint[key]], do_resize=False, return_tensors="pt")
                self.assertTrue(torch.equal(integer.view(torch.int16),
                                            gold.pixel_values.bfloat16().view(torch.int16)))
        self.assertNotEqual(self.z["R"]["0"]["bf16_sha256"], self.z["R"]["0"]["uint8_bf16_sha256"])

    def test_physical_inverse(self):
        p = images.image_processor()
        px = n5.pixels(self.q, self.z, "Q", "0")
        blocks = px.float().numpy().reshape(24, 24, 2, 2, 3, 2, 14, 14)
        np.testing.assert_array_equal(blocks[:, :, :, :, :, 0], blocks[:, :, :, :, :, 1])
        rgb = blocks[:, :, :, :, :, 0].transpose(0, 2, 5, 1, 3, 6, 4).reshape(672, 672, 3)
        restored = (rgb*p.image_std + p.image_mean)/p.rescale_factor
        cells = restored.reshape(24, 28, 24, 28, 3).transpose(0, 2, 1, 3, 4).reshape(576, 784, 3)
        actual = n5.inverse_moments(px)
        np.testing.assert_allclose(actual[0], cells.mean(1), rtol=0, atol=1e-11)
        np.testing.assert_allclose(actual[1], np.log1p(cells.std(1)), rtol=0, atol=1e-11)

    def test_frozen_eligibility(self):
        orig = self.z["branches"]["uint8"]
        self.assertEqual(orig["arms"], self.parent["arms"])
        for key in n5.BRANCHES:
            self.assertEqual(self.z["branches"][key]["eligible"], self.parent["eligible"])
        x = np.full((672, 672, 3), 144, np.uint8)
        q = n5.Source(x)
        _, _, parent = n4.transform(x, x)
        z = n5.measure(q, q, parent)
        for b in z["branches"].values():
            self.assertFalse(b["passed"])
            self.assertFalse(n5.assess(b["arms"], True)["passed"])
        # A branch below .01 still uses its own OO and original membership.
        vals = {"OO": .005, "00": .005, "11": -.005, "10": .0001, "01": .001}
        arms = {k: dict(contrast=abs(v), contrast_rgb=[v]*3) for k, v in vals.items()}
        self.assertTrue(n5.assess(arms, True)["passed"])
        self.assertFalse(n5.assess(arms, False)["passed"])

    def test_wrong_provenance(self):
        with self.assertRaises(ValueError):
            n5.pixels(self.q, self.z, "R", "O")
        altered = json.loads(json.dumps(self.z))
        altered["Q"]["1"]["bf16_sha256"] = "wrong"
        with self.assertRaises(ValueError):
            n5.pixels(self.q, altered, "Q", "1")
        altered["Q"]["0"]["sha256"] = "wrong"
        with self.assertRaises(ValueError):
            n5.Source(self.q).encode(altered["Q"])
