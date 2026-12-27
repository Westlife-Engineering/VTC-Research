"""D107. Artificial grids and independent all-pairs witnesses only."""
import unittest
from unittest.mock import patch

import numpy as np

import spatial_peaks as sp


def exhaustive(field):
    """Visit every unordered pair, including all nonedges and all ties."""
    v = field.reshape(-1).astype(np.float64)
    i, j = np.triu_indices(576, 1)
    local = ((abs(i // 24 - j // 24) + abs(i % 24 - j % 24)) == 1)
    upper, lower = np.maximum(v[i], v[j]), np.minimum(v[i], v[j])
    m, n = sorted(v, reverse=True)[:2]
    top = (upper == m) & (lower == n)
    values = (upper + lower) / 2
    return dict(d16=(m+n)/2, adjacent=max(values[local]), nonadjacent=max(values[~local]),
                top_adjacent=np.any(local & top), top_nonadjacent=np.any(~local & top))


class TestSpatialPeaks(unittest.TestCase):
    def test_all_pairs(self):
        rng = np.random.default_rng(107)
        cases = [rng.random(576, dtype=np.float32),
                 rng.integers(0, 8, size=576).astype(np.float32)/4,
                 np.zeros(576, dtype=np.float32)]
        # Only the sixth candidate can pair with the peak among these six.
        field = np.zeros(576, np.float32)
        field[[25, 1, 24, 26, 49, 575]] = [2., .5, .5, .5, .5, .25]
        cases.append(field)
        perm = sp.permutations(2)
        out = sp.evaluate(np.array(cases), perm)
        self.assertEqual(out["nonadjacent"][-1], 1.125)
        for idx, case in enumerate(cases):
            for key, value in exhaustive(case).items():
                self.assertEqual(out[key][idx], value, (idx, key))
            for j, row in enumerate(perm):
                self.assertEqual(out["random"][idx, j], exhaustive(case[row])["adjacent"])
        for name, flag in (("adjacent", "changed"), ("nonadjacent", "nonadjacent_changed"),
                           ("random", "random_changed")):
            limit = out["d16"][:, None] if name == "random" else out["d16"]
            self.assertTrue(np.all(out[name] <= limit))
            self.assertEqual(out[name].dtype, np.float64)
            np.testing.assert_array_equal(out[flag], out[name] < limit)

    def test_edges_no_wrap_and_ties(self):
        for i, j, edge in [(0, 1, True), (551, 575, True), (23, 24, False),
                           (0, 23, False), (0, 552, False), (0, 25, False)]:
            x = np.zeros(576, np.float32)
            x[i], x[j] = 2., 1.
            got = sp.evaluate(x)
            self.assertEqual(got["d16"][0], 1.5)
            self.assertEqual(got["top_adjacent"][0], edge)
            self.assertEqual(got["top_nonadjacent"][0], not edge)
            self.assertEqual(got["adjacent"][0], 1.5 if edge else 1.)
            self.assertEqual(got["nonadjacent"][0], 1. if edge else 1.5)
        x = np.zeros((4, 576), np.float32)
        x[0, [0, 23, 24]] = [2., 1., 1.]
        x[1, [0, 1, 2]] = 1.
        x[2, :] = 1.
        # Many second places; of them only a single one touches cell zero.
        x[3, 48:] = 1.
        x[3, [0, 1]] = [2., 1.]
        got = sp.evaluate(x)
        for key in ("top_adjacent", "top_nonadjacent"):
            self.assertTrue(got[key].all())
        self.assertFalse(got["changed"].any() or got["nonadjacent_changed"].any())
        self.assertEqual(got["random"].shape, (4, 0))

    def test_precision_and_distinct_witnesses(self):
        x = np.zeros((3, 576), dtype=np.float32)
        x[0, [0, 1]] = [1., np.nextafter(np.float32(1.), np.float32(2.))]
        x[1, [0, 575]] = [1., 2.**-60]
        x[2, [0, 1]] = [1., 2.**-60]
        got = sp.evaluate(x)
        self.assertEqual(got["d16"][0], 1. + 2.**-24)
        self.assertEqual(got["d16"][0], got["adjacent"][0])
        self.assertFalse(got["top_adjacent"][1] or got["changed"][1])
        self.assertFalse(got["top_nonadjacent"][2] or got["nonadjacent_changed"][2])

    def test_degree_and_seed(self):
        perm = sp.permutations(5)
        self.assertEqual(perm.dtype, np.int64)
        np.testing.assert_array_equal(perm[:3], sp.permutations(3, 42))
        self.assertFalse(np.array_equal(perm, sp.permutations(5, 107)))
        degree = np.zeros(576, dtype=int)
        edges = []
        for i in range(576):
            for j in (i+1, i+24):
                if j < 576 and (j-i == 24 or j//24 == i//24):
                    degree[i] += 1
                    degree[j] += 1
                    edges.extend((i, j))
        self.assertEqual(len(edges), 2208)
        self.assertEqual(np.bincount(degree).tolist(), [0, 0, 4, 88, 484])
        for row in perm:
            np.testing.assert_array_equal(np.sort(row), np.arange(576))
            np.testing.assert_array_equal(np.bincount(row[edges], minlength=576), degree)

    def test_batch_shapes_and_chunking(self):
        rng = np.random.default_rng(8)
        fields = rng.random((7, 4, 576), dtype=np.float32)
        fields.flags.writeable = False
        x = fields[:, 2, :]  # non-contiguous D101f-style view
        perm = np.vstack((np.arange(576), sp.permutations(5)))
        perm.flags.writeable = False
        out = sp.evaluate(x, perm)
        same = sp.evaluate(x.reshape(-1, 24, 24), perm, block=3, perm_block=2)
        self.assertEqual(out["random"].shape, (7, 6))
        np.testing.assert_array_equal(out["random"][:, 0], out["adjacent"])
        d96 = np.partition(fields.astype(np.float64)[:, 1:], -2, axis=-1)[..., -2:].mean(-1)
        self.assertEqual(out["d16"].tobytes(), d96[:, 1].tobytes())
        for key, values in out.items():
            np.testing.assert_array_equal(same[key], values)
        for i in range(len(x)):
            one = sp.evaluate(x[i].reshape(24, 24), perm, block=1, perm_block=1)
            for key in out:
                np.testing.assert_array_equal(one[key], out[key][i:i+1])
        np.testing.assert_array_equal(sp.evaluate(x, perm[1])["random"], out["random"][:, 1:2])

    def test_invalid_evidence(self):
        x = np.zeros(576, np.float32)
        for bad in (x.astype(np.float64), x[:575], x.reshape(12, 48), x+np.inf, x+np.nan,
                    x-1, x+3, np.empty((0, 576), np.float32)):
            with self.assertRaises(ValueError):
                sp.evaluate(bad)
        ids = np.arange(576)
        wrong = ids.copy()
        wrong[[0, 1]] = wrong[[1, 0]]
        for bad in (ids[:-1], ids.astype(float), ids+1, ids-1, ids*0, wrong):
            with self.assertRaises(ValueError):
                sp.evaluate(x, bad)
        for kwargs in (dict(block=0), dict(perm_block=False), dict(perm_block=1.5)):
            with self.assertRaises(ValueError):
                sp.evaluate(x, **kwargs)
        for n in (True, -1, 3.5):
            with self.assertRaises(ValueError):
                sp.permutations(n)
        with patch.object(sp, "_edges", return_value=np.ones(1)), self.assertRaises(ArithmeticError):
            sp.evaluate(x)


if __name__ == "__main__":
    unittest.main()
