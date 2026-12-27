import unittest
import numpy as np
from witnesses.subsets import fields, FULL, LEAVE, worst


class Subsets(unittest.TestCase):
    def test_all(self):
        x = np.random.default_rng(411).integers(0, 9, size=(9, 16, 8)).astype(np.float32)
        got = dict(fields(x))
        self.assertEqual(set(got), set(range(1, FULL + 1)))
        for k, v in got.items():
            np.testing.assert_array_equal(v, x[:, :, [j for j in range(8) if k & (1 << j)]].min(-1))
        np.testing.assert_array_equal(
            np.maximum.reduce([got[k] for k in LEAVE]), np.sort(x, axis=-1)[:, :, 1]
        )
        with self.assertRaises(ValueError):
            list(fields(x[:, :, :7]))

    def test_mixed(self):
        x = np.zeros((255, 3))
        x[np.array(LEAVE) - 1, :] = np.arange(8)[:, None] * np.array([1, 0, -1])
        np.testing.assert_array_equal(worst(x)[0], [7, 0, 0])
        np.testing.assert_array_equal(worst(x)[1], [7, 0, 0])
