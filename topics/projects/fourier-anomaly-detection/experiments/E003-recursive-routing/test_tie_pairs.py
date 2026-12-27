"""D81 synthetic CPU tests for paired vote plans and direction decomposition."""
import hashlib
import json
from types import SimpleNamespace
import unittest

import numpy as np

import tie_pairs as tp


def make_parents(votes, quota):
    rows = range(votes.shape[1])
    result = []
    for sign in (1, -1):
        keep = []
        for d, row in enumerate(votes):
            ordered = sorted(rows, key=lambda i: (-int(row[i]), sign*i))
            keep.extend(d*len(row)+j for j in sorted(ordered[:quota]))
        result.append(np.array(keep, dtype=np.int64))
    return result


def key(tag, donor, row=None):
    msg = json.dumps([42, "D81", tag, donor, row], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(msg.encode()).hexdigest()


class Plans(unittest.TestCase):
    def check(self, votes, quota, side):
        n, cells = votes.shape
        ids = [f"图{i}" for i in range(n)]
        o, r = make_parents(votes, quota)
        args = (o, r, votes.ravel(), ids, cells, side)
        for x in args[:3]:
            x.flags.writeable = False
        out = tp.plans(*args)
        self.assertEqual(tuple(out), ("origin", "reverse", "balanced", "opposite",
                                      "donors", "complement", "west", "east"))
        self.assertEqual(tuple(zip(tuple(out)[::2], tuple(out)[1::2])), tp.PAIRS)
        np.testing.assert_array_equal(out["origin"], o)
        np.testing.assert_array_equal(out["reverse"], r)
        donors = sorted(ids, key=lambda sid: key("donor", sid))[:n//2]
        for m, positions in out.items():
            self.assertEqual(positions.dtype, np.int64)
            self.assertTrue(np.all(np.diff(positions) > 0))
            self.assertEqual(len(positions), n*quota)
            np.testing.assert_array_equal(np.bincount(positions//cells, minlength=n),
                                          np.full(n, quota))
        for left, right in tp.PAIRS:
            np.testing.assert_array_equal(np.sort(np.concatenate([out[left], out[right]])),
                                          np.sort(np.concatenate([o, r])))
        for d, sid in enumerate(ids):
            sets = {m: set((p[p//cells == d] % cells).tolist()) for m, p in out.items()}
            a, b = sets["origin"], sets["reverse"]
            for m, keep in sets.items():
                self.assertTrue((a & b) <= keep <= (a | b))
                self.assertEqual(sorted(votes[d, list(keep)]), sorted(votes[d])[-quota:])
            self.assertEqual(sets["donors"], a if sid in donors else b)
            pool = a ^ b
            west = sorted(pool, key=lambda i: (i % side, key("column", sid, i)))[:len(pool)//2]
            self.assertEqual(sets["west"], set(west) | (a & b))
            first = int(key("first", sid)[:2], 16) % 2
            u = sorted(a-b, key=lambda i: key("origin", sid, i))
            v = sorted(b-a, key=lambda i: key("reverse", sid, i))
            keep = set(u[first::2]) | set(v[1-first::2]) | (a & b)
            self.assertEqual(sets["balanced"], keep)
        # Permuting donor blocks and their IDs together must only relabel rows.
        rev = votes[::-1].copy()
        p, q = make_parents(rev, quota)
        swapped = tp.plans(p, q, rev.ravel(), ids[::-1], cells, side)
        for m, arr in out.items():
            np.testing.assert_array_equal(swapped[m].reshape(n, quota) % cells,
                                          (arr.reshape(n, quota) % cells)[::-1])

    def test_shared_and_partial_ties(self):
        votes = np.array([[1]*9, list(range(9)), [4, 2, 2, 2, 2, 2, 2, 2, 0],
                          [8, 6, 6, 6, 4, 4, 2, 2, 1]], dtype=np.int64)
        for quota in (1, 3, 4, 5, 8, 9):
            with self.subTest(quota=quota):
                self.check(votes, quota, 3)

    def test_entire_boundaries_and_columns(self):
        self.check(np.zeros((6, 16), np.int64), 8, 4)
        self.check(np.random.default_rng(42).integers(0, 4, (8, 25), dtype=np.int64), 11, 5)

    def test_invalid(self):
        votes = np.ones(8, dtype=np.int64)
        o, r = make_parents(votes.reshape(2, 4), 2)
        ids = ["a", "b"]
        for original, reverse in ((o[::-1], r), (o, o), (o[:-1], r),
                                  (o.astype(np.int32), r), (o, r+1)):
            with self.assertRaises(ValueError):
                tp.plans(original, reverse, votes, ids, 4, 2)
        for bad in (votes.astype(np.int32), votes[:-1], -votes):
            with self.assertRaises(ValueError):
                tp.plans(o, r, bad, ids, 4, 2)
        with self.assertRaises(ValueError):
            tp.plans(o, r, votes, ids, 4, 3)
        with self.assertRaises(ValueError):
            tp.plans(o, r, votes, ["x", "x"], 4, 2)
        with self.assertRaises(ValueError):
            tp.plans(o, r, votes, ids+["c"], 4, 2)


class Decomposition(unittest.TestCase):
    def test_chunked_crosscheck(self):
        from vote_bank import direct

        n = 2*256+7
        rng = np.random.default_rng(238)
        x = rng.normal(size=(n, 19))
        x /= np.linalg.norm(x, axis=1)[:, None]
        # Noncontiguous int32 slices have the same layout as the D71 first-ten view.
        neighbors = np.array([rng.choice(n, 20, replace=False) for _ in range(n)], np.int32)
        full, ix = neighbors[:, :10], neighbors[:, 10:]
        out = tp.decomposition(x, full, ix)
        self.assertEqual(set(out), {"err", "a", "b", "norm", "bad"})
        for name, data in out.items():
            self.assertEqual(data.shape, (n,))
            self.assertEqual(data.dtype, np.bool_ if name == "bad" else np.float64)
        self.assertFalse(out["bad"].any())
        g = SimpleNamespace(x=x)
        e, f = direct(g, full)
        z, i = direct(g, ix)
        self.assertEqual(f+i, 0)
        np.testing.assert_array_equal(out["err"], (1.-(z*e).sum(1).clamp(-1., 1.)).numpy())
        # Independent vector construction uses a NumPy mean over neighbors.
        residual = x-x[full].mean(axis=1)
        norm = np.linalg.norm(residual, axis=1)
        unit = residual/norm[:, None]
        delta = (x[full].mean(axis=1)-x[ix].mean(axis=1))/norm[:, None]
        a = np.einsum("ij,ij->i", delta, unit)
        b = np.linalg.norm(delta-a[:, None]*unit, axis=1)**2
        for k, ref in (("norm", norm), ("a", a), ("b", b)):
            np.testing.assert_allclose(out[k], ref, rtol=0, atol=1.e-13)
        predicted = 1.-(1.+a)/np.sqrt((1.+a)**2+b)
        np.testing.assert_allclose(out["err"], predicted, rtol=0, atol=1.e-13)
        same = tp.decomposition(x, full, full)
        self.assertTrue(np.all(same["a"] == 0))
        self.assertTrue(np.all(same["b"] == 0))
        self.assertLess(float(same["err"].max()), 1.e-13)

    def test_fallback_and_geometry(self):
        x = np.repeat(np.array([[1., 0.], [0., 1.], [0., -1.]]), 10, axis=0)
        full = np.tile(np.arange(10, 20, dtype=np.int32), (30, 1))
        ix = full+10
        out = tp.decomposition(x, full, ix)
        valid = ~out["bad"]
        np.testing.assert_array_equal(valid, np.arange(30) < 10)
        np.testing.assert_allclose(out["a"][valid], -1.)
        np.testing.assert_allclose(out["b"][valid], 1.)
        np.testing.assert_allclose(out["err"][valid], 1.)
        np.testing.assert_allclose(out["norm"][10:20], 0.)
        np.testing.assert_allclose(out["norm"][20:], 2.)
        self.assertTrue(np.isnan(out["a"][~valid]).all())
        self.assertTrue(np.isnan(out["b"][~valid]).all())
        np.testing.assert_allclose(out["err"][~valid], 0.)
        both = tp.decomposition(x, full, full)
        self.assertEqual(both["bad"].sum(), 10)
        self.assertTrue(np.isfinite(both["err"]).all())

    def test_near_fallback(self):
        x = np.repeat(np.array([[1., 0.], [0., 1.], [1., -2.e-8]]), 10, axis=0)
        full = np.tile(np.arange(10, 20, dtype=np.int32), (30, 1))
        kept = full+10
        out = tp.decomposition(x, full, kept)
        self.assertFalse(out["bad"][0])
        self.assertAlmostEqual(out["err"][0], 1.+1./np.sqrt(2.))
        x[20:, 1] = -0.5e-8
        out = tp.decomposition(x, full, kept)
        self.assertTrue(out["bad"][0])
        self.assertTrue(np.isnan(out["a"][0]) and np.isnan(out["b"][0]))
        self.assertAlmostEqual(out["err"][0], 1.-1./np.sqrt(2.))

    def test_shapes_and_nonfinite(self):
        x = np.ones((10, 2))
        ids = np.tile(np.arange(10, dtype=np.int32), (10, 1))
        for bad in (ids.astype(np.int64), ids+1, ids-1, ids[:, :-1], ids[:-1]):
            with self.assertRaises(ValueError):
                tp.decomposition(x, ids, bad)
        with self.assertRaises(ValueError):
            tp.decomposition(x.astype(np.float32), ids, ids)
        x[-1, 0] = np.nan
        with self.assertRaises(ValueError):
            tp.decomposition(x, ids, ids)


if __name__ == "__main__":
    unittest.main()
