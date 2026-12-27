"""Small independent enumerations for the R42 mathematical kernel."""
from itertools import combinations
from math import comb
import unittest
from unittest.mock import patch

import numpy as np

import donor_cell as dc


def brute(cell, k):
    """Enumerate subsets by donor, without bit masks or the union formula."""
    n = cell.shape[-1]
    ids = range(n)
    a = max(min(row) for row in cell)
    c = min(max(cell[:, j]) for j in ids)
    z = min(max(cell[p, (j+p) % n] for p in range(4)) for j in ids)
    keep = common = 0
    for seq in combinations(ids, k):
        sub = cell[:, list(seq)]
        keep += int(max(min(row) for row in sub) == a)
        common += int(min(max(col) for col in sub.T) <= a)
    return dict(independent=a, joint=c, shuffled=z, probability=keep/comb(n, k),
                common=common/comb(n, k), intersection=sum(max(col) <= a for col in cell.T),
                min_supply=min(sum(row <= a) for row in cell))


class DonorCell(unittest.TestCase):
    def test_against_enumeration(self):
        rng = np.random.default_rng(42)
        for n in (1, 2, 3, 7, 8, 9, 12, 16, 17, 24, 25, 31, 32):
            cells = rng.integers(0, 7, (2, 3, 4, n)).astype(np.float32)
            ks = {1, n, min(2, n)}
            if n <= 12:
                ks.update(range(1, n+1))
            for k in sorted(ks):
                with self.subTest(n=n, k=k):
                    got = dc.summarize(cells, k)
                    for index in np.ndindex(2, 3):
                        expected = brute(cells[index], k)
                        self.assertEqual(got.keys(), expected.keys())
                        for key in got:
                            self.assertEqual(got[key][index], expected[key], (key, index))

    def test_split_suppliers_and_shuffle_direction(self):
        # Four distinct zero witnesses. Left-rotation puts them all at pseudo-image 0.
        cell = np.ones((4, 12), np.float32)
        cell[np.arange(4), np.arange(4)] = 0
        q = dc.summarize(cell)
        for name, value in q.items():
            self.assertIsInstance(value, np.ndarray)
            self.assertEqual(value.shape, ())
            self.assertEqual(value.dtype, np.float64 if name in ("common", "probability")
                             else np.uint8 if name in ("intersection", "min_supply") else np.float32)
        self.assertEqual(q["independent"], 0)
        self.assertEqual(q["joint"], 1)
        self.assertEqual(q["shuffled"], 0)
        self.assertEqual(q["probability"], comb(8, 4)/comb(12, 8))
        self.assertEqual(q["common"], 0)
        self.assertEqual(q["intersection"], 0)
        self.assertEqual(q["min_supply"], 1)

    def test_ties_and_high_bit(self):
        cell = np.ones((4, 32), np.float32)
        q = dc.summarize(cell)
        self.assertEqual(q["intersection"], 32)
        self.assertEqual(q["min_supply"], 32)
        self.assertEqual(q["common"], 1)
        self.assertEqual(q["probability"], 1)
        # Only bit 31 is eligible, by one float32 step. No tolerance or smoothing.
        cell[:, 31] = np.nextafter(np.float32(1), np.float32(0))
        for k in (1, 8, 16, 32):
            q = dc.summarize(cell, np.int64(k))
            self.assertEqual(q["intersection"], 1)
            self.assertEqual(q["min_supply"], 1)
            self.assertEqual(q["common"], k/32)
            self.assertEqual(q["probability"], k/32)
            self.assertEqual(q["shuffled"], 1)
        # Easier corners need only reach the cell threshold, not their own optimum.
        cell[:3, 1] = 0
        q = dc.summarize(cell)
        self.assertEqual(q["intersection"], 1)
        self.assertEqual(q["common"], q["probability"])

    def test_no_probability_path(self):
        x = np.arange(28, dtype=np.float32).reshape(4, 7)
        with patch.object(dc, "_probabilities", side_effect=AssertionError):
            result = dc.summarize(x, None)
        self.assertEqual(set(result), {"independent", "joint", "shuffled"})
        ref = brute(x, 1)
        for key in result:
            self.assertEqual(result[key], ref[key])

    def test_strides_blocks_and_no_mutation(self):
        rng = np.random.default_rng(11)
        raw = rng.random((5, 3, 4, 32), dtype=np.float32)
        x = raw.transpose(1, 0, 2, 3)[..., ::-1]
        saved = x.copy()
        x.flags.writeable = False
        expected = dc.summarize(saved)
        with patch.object(dc, "_BLOCK", 4):
            actual = dc.summarize(x)
        np.testing.assert_array_equal(x, saved)
        for key in actual:
            np.testing.assert_array_equal(actual[key], expected[key])
        empty = dc.summarize(np.empty((2, 0, 4, 8), np.float32))
        self.assertTrue(all(v.shape == (2, 0) for v in empty.values()))

    def test_invariants(self):
        d = np.random.default_rng(7).integers(0, 10, (23, 4, 32)).astype(np.float32)
        x = dc.summarize(d)
        a = x["independent"]
        self.assertTrue(np.all(a <= x["joint"]))
        self.assertTrue(np.all(a <= x["shuffled"]))
        self.assertTrue(np.all(x["common"] <= x["probability"]))
        np.testing.assert_array_equal(x["intersection"] > 0, a == x["joint"])
        rolled = np.stack([np.roll(d[:, p], -p, axis=-1) for p in range(4)], axis=1)
        z = dc.summarize(rolled, None)
        np.testing.assert_array_equal(a, z["independent"])
        np.testing.assert_array_equal(x["shuffled"], z["joint"])
        reverse = dc.summarize(d[..., ::-1])
        full = dc.summarize(d, 32)
        for key in x.keys() - {"shuffled"}:
            np.testing.assert_array_equal(x[key], reverse[key])
        np.testing.assert_array_equal(full["probability"], np.ones(len(d)))
        np.testing.assert_array_equal(full["common"], x["intersection"] > 0)
        for key in ("probability", "common"):
            self.assertTrue(np.all(dc.summarize(d, 7)[key] <= x[key]))

    def test_reject_invalid_inputs(self):
        good = np.ones((4, 8), dtype=np.float32)
        for x in (good.tolist(), good.astype(np.float64), good.astype(int),
                  good.ravel(), good[:3], good[:, :0], np.ones((4, 33), np.float32)):
            with self.assertRaises(ValueError):
                dc.summarize(x, None)
        for v in (np.nan, np.inf, -np.inf):
            x = good.copy()
            x[2, 7] = v
            with self.assertRaises(ValueError):
                dc.summarize(x)
        for k in (True, np.bool_(False), 1.0, 0, -1, 9, [8]):
            with self.assertRaises(ValueError):
                dc.summarize(good, k)


if __name__ == "__main__":
    unittest.main()

