"""Synthetic arithmetic only. No cohort or GPU access."""
import unittest
from itertools import combinations
import numpy as np
from samplingnull.geometry import plan, resize, edit, SIDE, HALF, TEMPLATES
from samplingnull.signed import generate, signs3, signed_images
from samplingnull.score import ranks,spaced,N
from PIL import Image


class NullSamples(unittest.TestCase):
    def test_spacing(self):
        scores = np.zeros((1,N*N))
        scores[0,:4] = [1.,.8,.7,.6]
        # Two steps are 36.57 source pixels under resize and 28 in crop.
        self.assertEqual(spaced(scores,1024).positions.tolist(),[[0,2]])
        self.assertEqual(spaced(scores,784).positions.tolist(),[[0,3]])

    def test_quantization(self):
        rng = np.random.default_rng(155)
        image = rng.integers(64,191,(1024,1024,3),dtype=np.uint8)
        low = resize(Image.fromarray(image),SIDE).tobytes()
        site = 0
        a = plan(image,site,48)
        b = generate(image,TEMPLATES[site],48)
        self.assertTrue((a[-1,:,HALF] <= b[-1,:,HALF]).all())
        self.assertGreater(b[-1,:,HALF].sum(),0)
        self.assertTrue((b[-1].sum(-1)==0).all())
        for rgb in edit(image,a,site):
            self.assertEqual(low, resize(rgb,SIDE).tobytes())
        changes = []
        for _,rgb in signed_images(image,b,site):
            self.assertEqual(low, resize(rgb,SIDE).tobytes())
            changes.append(np.asarray(rgb)[b[0],b[1]].astype(int)-image[b[0],b[1]])
        np.testing.assert_array_equal(np.stack(changes[::2]),-np.stack(changes[1::2]))
        for v in changes:
            np.testing.assert_array_equal(abs(v),abs(changes[0]))
        self.assertTrue(np.all(signs3(site)[2:].sum(-1)==0))

    def test_saturated(self):
        image = np.full((1024,1024,3),255,np.uint8)
        for patch in [plan(image,1,16),generate(image,TEMPLATES[1],24)]:
            self.assertTrue((patch[2]==0).all())

    def test_rank(self):
        rng = np.random.default_rng(21)
        s = rng.integers(0,6,(16,3,4))
        s[0,0,2] = 10
        expected = np.zeros_like(s,dtype=float)
        for i in range(16):
            sets = combinations([j for j in range(16) if j!=i],14)
            for subset in sets:
                t = s[list(subset),:,0].max(0)
                expected[i] += s[i]>t[:,None]
        np.testing.assert_allclose(expected/15,ranks(s),atol=1.e-15)
