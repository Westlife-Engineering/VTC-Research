from unittest import TestCase
import numpy as np
from peakspace.peaks import select
from witnesses.sparse import remove, replace


class Sparse(TestCase):
    def test_dense(self):
        n = 4
        rng = np.random.default_rng(456)
        for kind in ("ties", "float"):
            x = rng.random((n * n, 3, n * n)).astype(np.float32)
            if kind == "ties":
                x = np.round(25 * x)
            d = x.min(2)
            current = x[np.arange(n * n), d.argmin(1)]
            ix = np.argsort(current, axis=-1, kind="stable")[:, :10]
            top = np.take_along_axis(current, ix, axis=1)
            y, col = np.divmod(np.arange(n * n), n)
            for radius in (0, 1):
                data, updates = remove(d, ix, top, radius, n)
                truth = []
                for k in range(3 * n * n):
                    j, c = divmod(k, n * n)
                    u = x.copy()
                    keep = (abs(y - y[c]) <= radius) & (abs(col - col[c]) <= radius)
                    u[:, j, keep] = np.inf
                    expected = u.min((1, 2))
                    np.testing.assert_array_equal(replace(d.min(1), updates, k), expected)
                    truth.append(expected)
                gold = select(np.stack(truth), n, "g2")
                np.testing.assert_array_equal(gold.positions, data["peaks"])
                np.testing.assert_array_equal(gold.score, data["raw"])
