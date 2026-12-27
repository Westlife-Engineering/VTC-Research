"""Local CPU sanity tests, distinct from the registered accelerator measurements."""
import unittest
import numpy as np
from PIL import Image
from fastpixels.coeff import SIDES,coefficients,cpu
from fastpixels.samples import fixtures


class Filter(unittest.TestCase):
    def test_contract(self):
        with self.assertRaises(ValueError):
            coefficients(512)
        for side in SIDES:
            lo,w=coefficients(side)
            assert np.all(np.diff(lo)>=0)
            assert np.max(np.abs(w.sum(1)-(1<<22)))<=w.shape[1]

    def test_known_inputs(self):
        images=dict(fixtures())
        for label in ("bars","noise"):
            x=np.asarray(images[label])
            for side in SIDES:
                with self.subTest(label=label,side=side):
                    expected=np.asarray(images[label].resize((side,side),Image.Resampling.BICUBIC))
                    np.testing.assert_array_equal(cpu(x,side),expected)


if __name__=="__main__":
    unittest.main()
