from unittest import TestCase
import numpy as np
from jointref.match import views, wrong, mapping


class Match(TestCase):
    def test_rotation(self):
        rng = np.random.default_rng(3401)
        a, b = rng.normal(size=(2, 7, 8, 121)).astype("f")
        for k in range(1, 8):
            p = wrong(a, b, k)
            np.testing.assert_array_equal(p, views(a, np.roll(b, -k, axis=1))[1])
        np.testing.assert_array_equal(views(a, a)[1], a.min(1))

    def test_position(self):
        x = mapping(28, 56)
        np.testing.assert_array_equal(np.bincount(x), np.full(28 * 28, 4))
        np.testing.assert_array_equal(mapping(20, 56, True), mapping(20, 56)[::-1])

    def test_free(self):
        x = np.array([[[0.0, 2.0], [2.0, 0.0]]])
        y = 2 - x
        free, same = views(x, y)
        np.testing.assert_array_equal(free, [[0.0, 0.0]])
        np.testing.assert_array_equal(same, [[1.0, 1.0]])
        np.testing.assert_array_equal(wrong(x, y, 1), free)
