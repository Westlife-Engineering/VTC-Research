"""Independent NumPy comparisons for the packed CPU kernel."""

import json
import unittest

import numpy as np

from sp_compare import evaluate, kernel


SAMPLES = 2001


def row_pointers(tables):
    return [
        table.ctypes.data + np.arange(len(table), dtype=np.uintp) * table.strides[0]
        for table in tables
    ]


def pack(micro, fp, rank):
    return (micro | (fp << 8) | (rank << 16)).astype(np.uint32)


def references(controls):
    return tuple(
        np.vstack((vals, reduce(vals, axis=0), vals[0]))
        for vals, reduce in zip(controls, (np.max, np.min, np.max), strict=True)
    )


def expected(ids, tables, den, controls):
    entries = np.stack([table[ids[..., p]] for p, table in enumerate(tables)])
    ap = len(tables) == 1
    if ap:
        rank = entries[0]
        micro = fp = np.full(rank.shape, -1)
    else:
        micro = np.sum(entries % 256, axis=0)
        fp = np.sum((entries // 256) % 256, axis=0)
        auc = (entries // 65536) / den[:, None, None, :]
        rank = np.add.accumulate(auc, axis=0)[-1] / len(tables)

    def passes(m, f, a):
        if ap:
            return rank > a
        return (micro > m) & (fp <= f) & (rank - a >= -1.e-14)

    against = np.ones(rank.shape, dtype=np.bool_)
    for control in zip(*controls, strict=True):
        against &= passes(*control)
    under = passes(micro[:, :1], fp[:, :1], rank[:, :1])
    if ap:
        over = rank[:, :1] > rank
        facets = np.full((*rank.shape[:2], 4), -1, dtype=np.int16)
    else:
        over = ((micro[:, :1] > micro) & (fp[:, :1] <= fp)
                & (rank[:, :1] - rank >= -1.e-14))
        better = (micro[..., None, 1:] > controls[0][:, 1:]).all(axis=-2)
        fewer = (fp[..., None, 1:] <= controls[1][:, 1:]).all(axis=-2)
        higher = (rank[..., None, 1:] - controls[2][:, 1:] >= -1.e-14).all(axis=-2)
        facets = np.stack(
            [mask.sum(axis=-1) for mask in (better, fewer, higher, better & ~fewer & higher)],
            axis=-1,
        ).astype(np.int16)

    def bits(mask):
        return np.packbits(mask[..., 1:], axis=-1, bitorder="big")

    return dict(
        observ=np.stack([m[..., 0] for m in (micro, fp, rank)], axis=-1).astype(np.float64),
        vs24=bits(against), over=bits(over), under=bits(under), facets=facets,
        average=np.stack([m[..., 1:].mean(axis=-1) for m in (micro, fp, rank)], axis=-1),
    )


class Compare(unittest.TestCase):
    def check(self, ids, tables, den, controls):
        got = evaluate(ids, row_pointers(tables), den, references(controls))
        want = expected(ids, tables, den, controls)
        self.assertEqual(got.keys(), want.keys())
        for name in want:
            with self.subTest(name=name):
                self.assertEqual(got[name].shape, want[name].shape)
                self.assertEqual(got[name].dtype, want[name].dtype)
                if name == "average":
                    np.testing.assert_allclose(got[name], want[name], rtol=0, atol=8e-15)
                else:
                    np.testing.assert_array_equal(got[name], want[name])
        np.testing.assert_array_equal(got["over"][:, 0], 0)
        np.testing.assert_array_equal(got["under"][:, 0], 0)
        return got

    def test_random(self):
        for products, roles in ((1, 5), (12, 11), (15, 18)):
            with self.subTest(products=products, roles=roles):
                rng = np.random.default_rng(911 + products)
                den = rng.integers(39_000, 40_000, (products, SAMPLES), dtype=np.int32)
                controls = (
                    rng.integers(2 * products, 7 * products, (24, SAMPLES), dtype=np.uint16),
                    rng.integers(products, 4 * products, (24, SAMPLES), dtype=np.uint16),
                    rng.integers(65, 90, (24, SAMPLES)) / 100,
                )
                tables = []
                n_ids = 19
                for _ in range(products):
                    shape = (n_ids, SAMPLES)
                    if products == 1:
                        table = rng.integers(70, 101, shape) / 100
                    else:
                        table = pack(
                            rng.integers(0, 15, shape, dtype=np.uint32),
                            rng.integers(0, 4, shape, dtype=np.uint32),
                            rng.integers(30_000, 39_000, shape, dtype=np.uint32),
                        )
                    tables.append(table)
                ids = rng.integers(0, n_ids, (3, roles, products), dtype=np.uint32)
                ids[:, 4] = ids[:, 0]
                got = self.check(ids, tables, den, controls)
                np.testing.assert_array_equal(got["over"][:, 4], 0)
                np.testing.assert_array_equal(got["under"][:, 4], 0)

    def test_ap_boundaries(self):
        values = np.full((5, SAMPLES), .5)
        controls = (
            np.zeros((24, SAMPLES), dtype=np.uint16),
            np.zeros((24, SAMPLES), dtype=np.uint16),
            np.full((24, SAMPLES), .5),
        )
        values[1, [1, 2, 8, 9, 2000]] = np.nextafter(.5, 1.)
        values[1, [3, 10]] = np.nextafter(.5, 0.)
        values[1, 0] = .75
        controls[2][23, 2] = values[1, 2]
        for c in controls:
            c[0, 1] = 0
        ids = np.arange(5, dtype=np.uint32).reshape(1, 5, 1)
        got = self.check(ids, [values], np.zeros((1, SAMPLES), dtype=np.int32), controls)
        self.assertEqual(got["observ"][0, 1, 2], .75)
        self.assertEqual(got["vs24"][0, 1, 0], 0x81)
        self.assertEqual(got["under"][0, 1, 0], 0xC1)
        self.assertEqual(got["over"][0, 1, 0], 0x20)
        self.assertEqual(got["vs24"][0, 1, 1], 0x80)
        self.assertEqual(got["vs24"][0, 1, -1], 0x01)
        np.testing.assert_array_equal(got["facets"], -1)

    def test_roc_boundaries(self):
        products = 12
        shape = (5, SAMPLES)
        den = np.full((products, SAMPLES), 65535, dtype=np.int32)
        counts = np.zeros(shape, dtype=np.uint32)
        numerators = np.full(shape, 32767, dtype=np.uint32)
        tables = [pack(counts, counts, numerators) for _ in range(products)]
        micro = np.full(shape, 10, dtype=np.uint32)
        fp = np.full(shape, 10, dtype=np.uint32)
        micro[1, [1, 2, 8, 9, 10, 2000]] = 11
        micro[1, [3, 11]] = 9
        fp[1, 2] = 11
        numerators[1, 10] -= 1
        numerators[1, 11] += 1
        tables[0] = pack(micro, fp, numerators)
        for table in tables:
            table[1, 0] = 0xFFFFFFFF
        rank = np.add.accumulate(np.full(products, 32767 / 65535))[-1] / products
        controls = (
            np.full((24, SAMPLES), 10, dtype=np.uint16),
            np.full((24, SAMPLES), 10, dtype=np.uint16),
            np.full((24, SAMPLES), rank),
        )
        controls[2][23, 8] += 0.9e-14
        controls[2][23, 9] += 1.1e-14
        ids = np.repeat(np.arange(5, dtype=np.uint32).reshape(1, 5, 1), products, axis=2)
        got = self.check(ids, tables, den, controls)
        np.testing.assert_equal(got["observ"][0, 1], (255 * products, 255 * products, 1.))
        np.testing.assert_equal(got["facets"][0, 1], (6, 1999, 1998, 1))
        self.assertEqual(got["vs24"][0, 1, 0], 0x81)
        self.assertEqual(got["vs24"][0, 1, 1], 0x00)
        self.assertEqual(got["over"][0, 1, 0], 0x20)
        self.assertEqual(got["under"][0, 1, 1], 0x80)
        self.assertEqual(got["vs24"][0, 1, -1], 0x01)

    def test_layout_and_provenance(self):
        values = np.zeros((1, SAMPLES), dtype=np.float64)
        pointers = row_pointers([values])
        den = np.zeros((1, SAMPLES), dtype=np.int32)
        refs = tuple(np.zeros((26, SAMPLES), dtype=t) for t in (np.uint16, np.uint16, np.float64))
        ids = np.zeros((2, 5, 1), dtype=np.uint32)
        with self.assertRaises(ValueError):
            evaluate(ids[:, ::-1, :], pointers, den, refs)
        ids[1, -1, 0] = 1
        with self.assertRaises(IndexError):
            evaluate(ids, pointers, den, refs)
        self.assertEqual(evaluate(ids[:0], pointers, den, refs)["over"].shape, (0, 5, 250))
        fn, info = kernel()
        _, second = kernel()
        info["flags"].clear()
        self.assertTrue(second["flags"])
        self.assertIs(fn, kernel()[0])
        self.assertEqual(len(second["binary"]), 64)
        json.dumps(second, sort_keys=True)


if __name__ == "__main__":
    unittest.main()
