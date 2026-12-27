"""Synthetic CPU-only D100 tests, independent of study state and assets."""
from types import SimpleNamespace
import unittest

import numpy as np

import donor_vote as dv


def htable(n, value):
    h = np.full((n, n), value, dtype=np.float32)
    np.fill_diagonal(h, np.inf)
    return h


def oracle(d, h, ids):
    # Explicit directed donor pairs, no sorting or diagonal sentinels needed.
    return np.stack([sum((d[i] > h[k, i]).astype(int) for k in ids if k != i) for i in ids])


class Votes(unittest.TestCase):
    def test_asymmetric_and_tied(self):
        for n in (12, 32):
            rng = np.random.default_rng(n)
            h8, h16, d8, d16 = [rng.integers(0, 17, size=(n, m)).astype("f4")/8
                                  for m in (n, n, 2304, 2304)]
            for h in (h8, h16):
                np.fill_diagonal(h, np.inf)
            idx = sorted(rng.permutation(n)[:8])
            delta = rng.integers(0, 24, size=(n, 2))
            model = dv.plan(h8, h16, idx, delta)
            v = oracle(d16, h16, range(n))
            np.testing.assert_array_equal(dv.votes(d16, model.t16), v)
            moved = np.stack([np.roll(row.reshape(24, 24, 4), (dy, dx), axis=(0, 1))
                               for row, (dy, dx) in zip(v, delta, strict=True)])
            got = dv.score(d8, d16, model)
            self.assertEqual(tuple(got), dv.FIELDS)
            self.assertTrue(all(type(x) is float for x in got.values()))
            self.assertEqual(got["vote16"], v.sum(0).max())
            self.assertEqual(got["split16"], v.max(1).sum())
            self.assertEqual(got["shift16"], moved.sum(0).max())
            self.assertEqual(got["vote8"], oracle(d8, h8, range(n)).sum(0).max())
            self.assertEqual(got["vote16_n8"], oracle(d16, h16, idx).sum(0).max())
            self.assertEqual(got["nearest16"], np.min(d16, axis=0).max())
            self.assertEqual(got["mean16"], (sum(d16.astype(float))/n).max())

    def test_one_patch_distinct_from_one_cell(self):
        h = htable(12, 1)
        model = dv.plan(h, h, range(8), np.zeros((12, 2), dtype=int))
        d = np.ones((12, 2304), dtype=np.float32)
        self.assertFalse(dv.score(d, d, model)["vote16"])
        d[np.arange(12), np.arange(12) % 4] = np.nextafter(np.float32(1), np.float32(2))
        got = dv.score(d, d, model)
        self.assertEqual(got["vote16"], 3*11)
        self.assertEqual(got["vote16"], got["shift16"])
        self.assertEqual(got["split16"], 12*11)
        self.assertEqual(got["vote16_n8"], 2*7)
        self.assertEqual(got["nearest16"], 1)
        self.assertGreater(got["mean16"], 1)

    def test_prefix_fits_both_axes(self):
        h = htable(12, 1)
        delta = np.zeros((12, 2), dtype=int)
        d = np.ones((12, 2304), dtype=np.float32)
        d[:8, 17] = 2
        a = dv.score(d, d, dv.plan(h, h, range(8), delta))
        h[8:, :8] = 2
        h[:8, 8:] = 0
        d[8:] = 0
        b = dv.score(d, d, dv.plan(h, h, range(8), delta))
        self.assertNotEqual(a["vote16"], b["vote16"])
        self.assertEqual(a["vote16_n8"], 56)
        self.assertEqual(a["vote16_n8"], b["vote16_n8"])

    def test_mask_and_bad_input(self):
        d = np.zeros((12, 12, 2304), dtype=np.float32)
        with self.assertRaises(AssertionError):
            dv.envelope(d)
        d[np.arange(12), np.arange(12)] = np.inf
        d[9, 1, -1] = 1
        h = dv.envelope(d)
        self.assertEqual(h[9, 1], 1)
        self.assertEqual(h[1, 9], 0)
        with self.assertRaises(AssertionError):
            dv.plan(h, h, [0]*8, np.zeros((12, 2), int))
        for x in (-.5, np.inf, np.nan):
            d[1, 9, 0] = x
            with self.assertRaises(AssertionError):
                dv.envelope(d)

    def test_original_patch_order(self):
        sim = np.zeros((12, 576+3*2304), np.float32)
        sim[:, 576:2880] = 1.00001
        sim[:, 2880:5184] = -1.00001
        sim[0, 5179] = .75
        a, b = dv.distances(sim)
        self.assertTrue((a == 0).all())
        self.assertEqual(b[0, -5], .25)
        self.assertEqual((b == 2).sum(), b.size-1)
        with self.assertRaises(AssertionError):
            dv.distances(sim.astype(float))

    def test_stream_order(self):
        h = htable(12, .5)
        models = {"D/P": dv.plan(h, h, range(8), np.zeros((12, 2), int))}
        rows, index, cache, seen = [], {}, {}, []
        for i in range(3):
            sid = str(i)
            rows.append(dict(id=sid, dataset="D", product="P", role="A", sha256=sid))
            cache[sid] = dict(id=sid, image=sid, signature={"visual_hash": sid}, file=sid)
            index[sid] = dict(id=sid, key="D/P", role="A", image=sid, n=12, physical=0,
                              visual=sid, support_index=None, signature=sid, cached=sid,
                              maps=dv._sha(np.full((4, 576), i/2, "f4")),
                              shard=0, maxima=dict(offset=10*i, length=10))

        def read(r, *, full):
            self.assertTrue(full)
            seen.append(r["id"])
            return dict(maxima=np.full((12, 576+3*2304), 1-int(r["id"])/2, "f4"))

        def collect():
            return dv._stream(rows[::-1], SimpleNamespace(index=index, read=read), models, cache,
                              lambda: None, lambda s: np.full((4, 576), 1-s[0, 0], "f4"),
                              lambda x: x["visual_hash"])

        scores, witness, total = collect()
        self.assertEqual(seen, ["0", "1", "2"])
        self.assertEqual(total, 30)
        self.assertEqual(scores["vote16"].tolist(), [132, 0, 0])
        self.assertEqual(witness["d8"], dv._sha(np.array([1., .5, 0.])))
        self.assertEqual(witness["d8"], witness["d16"])
        index["1"]["maps"] = "changed"
        with self.assertRaises(AssertionError):
            collect()


if __name__ == "__main__":
    unittest.main()
