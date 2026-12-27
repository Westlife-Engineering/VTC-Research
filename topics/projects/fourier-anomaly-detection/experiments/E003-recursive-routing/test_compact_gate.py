"""Synthetic verification of the G14 reference-axis crossing."""

import unittest
import numpy as np

import compact_gate as c
import map_store
import reference_gate as r


def example(n=12):
    rng = np.random.default_rng(42)
    merger = rng.random((n, n, 576), dtype=np.float32)
    taps = rng.random((3, n, n, 2304), dtype=np.float32)
    i = np.arange(n)
    merger[i, i] = 2
    taps[:, i, i] = np.inf
    normal = np.empty((n, 4, 576), np.float32)
    normal[:, 0] = merger.min(1)
    for j, tap in enumerate(taps, 1):
        normal[:, j] = tap.min(1).reshape(n,576,4).max(2)
    return normal, merger, taps


def manual(merger, taps, idx, key):
    # Directly omit the original image, independently of the stored self sentinel.
    result = []
    for i in idx:
        refs = [[j for j in (idx if k=="s" else range(len(merger))) if j!=i] for k in key]
        x = [merger[i, refs[0]].min(0)]
        for d in taps:
            patch = np.minimum.reduce([d[i, j] for j in refs[1]])
            x.append(patch.reshape(576,4).max(1))
        result.append(np.stack(x))
    return np.stack(result)


class TestCompactGate(unittest.TestCase):
    def assert_fit(self, actual, expected):
        self.assertEqual(set(actual), {"layers","PKB0131"})
        for key in actual:
            for v, ref in zip(actual[key], expected[key], strict=True):
                self.assertEqual(v.dtype, ref.dtype)
                self.assertEqual(v.shape, ref.shape)
                np.testing.assert_array_equal(v, ref)

    def test_all_support_axes_and_caps(self):
        for n in (12, 19):
            normal, merger, taps = example(n)
            for tensor in (normal, merger, taps):
                tensor.flags.writeable = False
            order = np.random.default_rng(42).permutation(n)
            for cap in (8, 16):
                idx = np.sort(order[:cap])
                fits = c.train(normal, merger, taps, idx)
                self.assertEqual(tuple(fits), ("ff","fs","sf","ss"))
                fs, source, held = r.partial_fit(normal, taps, idx.tolist(), "loo")
                self.assertFalse(held)
                self.assertEqual(source, idx.tolist())
                self.assert_fit(fits["fs"], r.estimate(fs))
                self.assert_fit(fits["ff"], r.estimate(normal[idx]))
                for key in c.KEYS:
                    expected = manual(merger, taps, idx, key)
                    self.assert_fit(fits[key], r.estimate(expected))
                    if cap >= n:
                        self.assert_fit(fits[key], r.estimate(normal))
                    if key == "fs":
                        np.testing.assert_array_equal(expected, fs)
                if cap < n:
                    self.assertFalse(np.array_equal(fits["ff"]["PKB0131"][0],
                                                    r.estimate(normal)["PKB0131"][0]))

    def test_query_identity_and_exact_signals(self):
        n = 12
        normal, merger, taps = example(n)
        idx = [0, 2, 4, 5, 6, 7, 9, 10]
        fits = c.train(normal, merger, list(taps), idx)
        rng = np.random.default_rng(77)
        sim = rng.random((n,map_store.WIDTH),dtype=np.float32)
        full = map_store.expand(sim)
        middle = map_store.middle_only(sim,idx)
        a = map_store.expand(sim,idx)[0]
        # Physical retrieval need not be reconstructed from the stored full-library maxima.
        a = np.nextafter(a, np.float32(2))
        for arr in (full, middle, a):
            arr.flags.writeable = False
        query = c.fields(full, middle, a)
        branches = c.evaluate(full, middle, a, fits)
        for key in c.KEYS:
            x = np.vstack([full[0] if key[0]=="f" else a,
                           full[1:] if key[1]=="f" else middle[1:]])
            self.assertTrue(query[key].flags.c_contiguous)
            self.assertEqual(query[key].dtype, np.float32)
            np.testing.assert_array_equal(query[key], x)
            self.assertEqual(branches[key], r.route(x, fits[key]))
        query["ff"][0,0] = 2
        self.assertNotEqual(query["fs"][0,0], 2)
        self.assertNotEqual(full[0,0], 2)
        identity = c.train(normal, merger, taps, list(range(n)))
        for val, side in ((0., "L"),(2., "H")):
            maps = np.full((4,576),val,dtype=np.float32)
            out = c.evaluate(maps, maps, maps[0], identity)
            for entry in out.values():
                self.assertEqual(entry, r.route(maps, r.estimate(normal)))
                self.assertEqual(entry[0], side)

    def test_no_self_and_directed_subpatch_order(self):
        _, merger, taps = example(5)
        idx = [0,2,4]
        # No single reference covers all four patches of this cell.
        taps[0,0,2,:4] = [0,0,1,1]
        taps[0,0,4,:4] = [1,1,0,0]
        merger[0,idx,0] = 2
        normal = manual(merger,taps,list(range(5)),"ff")
        # The R00 diagonal is 2, but no value on it may be used in the minimum.
        merger[np.arange(5),np.arange(5)] = 0
        fits = c.train(normal,merger,taps,idx)
        expected = manual(merger,taps,idx,"ss")
        self.assertEqual(expected[0,0,0],2)
        self.assertEqual(expected[0,1,0],0)
        self.assertEqual(taps[0,0,[2,4],:4].max(1).min(),1)
        self.assert_fit(fits["ss"],r.estimate(expected))
        self.assertTrue((merger[np.arange(5),np.arange(5)]==0).all())

    def test_invalid_inputs(self):
        normal, merger, taps = example(5)
        for ids in ([],[0],[1,1],[2,1],[1,5],[-1,2],[1.,2.],[False,True]):
            with self.assertRaises(ValueError):
                c.train(normal,merger,taps,ids)
        for matrices in ((normal,merger,taps[:2]), (normal,merger.transpose(1,0,2),taps),
                         (normal,merger,taps[::-1]),(normal.astype(float),merger,taps)):
            with self.assertRaises(ValueError):
                c.train(*matrices,[0,1,3])
        taps[1,2,2,0] = 0
        with self.assertRaises(ValueError):
            c.train(normal,merger,taps,[0,1,3])
        f = np.ones((4,576),np.float32)
        for alt in (f.astype(float),f[:2],f*0,f*np.nan):
            with self.assertRaises(ValueError):
                c.fields(f,alt,f[0])
        with self.assertRaises(ValueError):
            c.fields(f,f,f[:1])
        with self.assertRaises(ValueError):
            c.evaluate(f,f,f[0],{})


if __name__ == "__main__":
    unittest.main()
