import numpy as np
from unittest import TestCase
from mapfusion.area import pixel_set
from dose.prefix import tangent, generate, K


class Prefix(TestCase):
    def test_union(self):
        for n, pair in [
            (300, (0, 89672)),
            (840, (330463, 331311)),
            (630, (629, 629)),
            (840, (0, 839 * 840 + 838)),
        ]:
            q = generate(pair, n, (3, 4), old=n * n - 1, wrong=0)
            np.testing.assert_array_equal(q["circle"], pixel_set(pair, n, K))
            for key, v in q.items():
                self.assertEqual(len(np.unique(v)), K)
            np.testing.assert_array_equal(q["circle"][:2048], q["delay2048"][:2048])
            np.testing.assert_array_equal(q["circle"][:512], q["delay512"][:512])
            np.testing.assert_array_equal(q["axis"][:512], q["axis512"][:512])

    def test_full(self):
        n = 300
        for pair in [(0, 301), (149 * 300 + 151, 150 * 300 + 155)]:
            u, v = tangent(pair, n)
            y, x = np.indices((1024, 1024), dtype=np.int64)

            def direct(j):
                dy = (2 * y + 1) * n - (2 * (j // n) + 1) * 1024
                dx = (2 * x + 1) * n - (2 * (j % n) + 1) * 1024
                return (dy * u + dx * v) ** 2 + 4 * (dy * v - dx * u) ** 2

            val = np.minimum(direct(pair[0]), direct(pair[1]))
            expected = np.argsort(val.ravel(), kind="stable")[:K]
            np.testing.assert_array_equal(generate(pair, n, (0, 1))["axis"], expected)
