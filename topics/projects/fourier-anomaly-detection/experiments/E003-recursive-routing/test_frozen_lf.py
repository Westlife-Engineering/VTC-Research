"""R57 synthetic CPU checks. No study records, reference tensors or image access."""
from itertools import product
import unittest

import numpy as np

import frozen_lf
import tracks


F = np.float32
N = 576
MODES = tuple(product((False, True), repeat=3))


def reference(g, a, r, *, freeze_base, freeze_rank, cover, k):
    """Independent oracle. Recompute from all selected rows or only the first."""
    d, rd = F(1) - g, F(1) - r
    for distances in (d, rd):
        np.fill_diagonal(distances, np.inf)
    alive = np.ones(N, dtype=bool)
    chosen = []
    y, x = np.divmod(np.arange(N), 24)
    penalty = np.zeros(N, dtype=F)
    for _ in range(k):
        ids = np.flatnonzero(alive)
        b = (d[chosen[:1] if freeze_base else chosen] if chosen else d).min(axis=0)[ids]
        z = (rd[chosen[:1] if freeze_rank else chosen] if chosen else rd).min(axis=0)[ids]
        if np.any(z != z[0]):
            rank = np.argsort(z, kind="stable")
            b[rank] = np.sort(b)
        scores = b + F(2) * np.maximum(F(0), a[ids] - F(.1) * penalty[ids])
        best = int(ids[scores.argmax()])
        chosen.append(best)
        alive[best] = False
        if cover:
            near = alive & (np.abs(y - y[best]) <= 1) & (np.abs(x - x[best]) <= 1)
            gain = np.maximum(F(0), g[best, near]) * a[best]
            penalty[near] = np.maximum(penalty[near], gain)
    return np.array(chosen, dtype=np.int64)


def options(base, rank, cover):
    return dict(freeze_base=base, freeze_rank=rank, cover=cover)


def random_gram(rng):
    x = rng.standard_normal((N, 20)).astype(F)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x @ x.T


class FrozenLF(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(57)
        cls.g, cls.r = random_gram(rng), random_gram(rng)
        cls.a = rng.random(N, dtype=F)
        for arr in (cls.g, cls.r, cls.a):
            arr.setflags(write=False)

    def test_original_order_and_factorial(self):
        for cover in (False, True):
            for k in (72, 192):
                expected, _ = tracks.select(tracks.LOW_FIXED, k, self.g, self.a, self.r,
                                            schedule="fixed" if cover else "off")
                if cover:
                    old, _ = tracks.native.select(tracks.LOW_FIXED, (24, 24), k, self.g, self.a, self.r)
                    np.testing.assert_array_equal(expected, old)
                for base, rank in product((False, True), repeat=2):
                    with self.subTest(base=base, rank=rank, cover=cover, k=k):
                        opts = options(base, rank, cover)
                        seq = frozen_lf.select(self.g, self.a, self.r, k=k, **opts)
                        self.assertEqual(seq.dtype, np.int64)
                        self.assertEqual(seq.shape, (k,))
                        np.testing.assert_array_equal(seq[:2], expected[:2])
                        if not base and not rank:
                            np.testing.assert_array_equal(seq, expected)
                        np.testing.assert_array_equal(seq, reference(self.g, self.a, self.r, k=k, **opts))

    def test_deletion_reassigns_remaining_values(self):
        # Directed fixture. After row 0, ordinary distances on 1..4 are
        # [1, .5, .25, 0]. Descending residual order is 2, 3, 4, 1.
        # Row 1 wins on A and consumes the largest *ordinary* value. The
        # surviving row 2 drops from 1 to .5, row 3 from .5 to .25.
        g = np.ones((N, N), F)
        r = g.copy()
        g[0, 1:5] = [0, .5, .75, 1]
        r[0, 1:5] = [.75, 0, .25, .5]
        g[1] = r[1] = F(0)
        g[1, 3] = r[1, 2] = F(1)
        a = np.zeros(N, F)
        a[:4] = [2, 1.125, 0, .2]

        def third(base, rank):
            return frozen_lf.select(g, a, r, k=3, **options(base, rank, False)).tolist()

        # .25 + .4 > .5. Freezing the whole mapped score would have selected 2.
        self.assertEqual(third(True, True), [0, 1, 3])
        self.assertEqual(third(False, True), [0, 1, 2])
        a[3] = 0
        self.assertEqual(third(True, True), [0, 1, 2])
        self.assertEqual(third(True, False), [0, 1, 3])

    def test_tied_remaining_ranks_and_coverage(self):
        # After 1 drops, adjusted is constant on the remaining candidates.
        # The original value at 5 must stay there, not move to the last row.
        g = np.ones((N, N), F)
        r = g.copy()
        g[0, 5] = r[0, 1] = F(0)
        a = np.zeros(N, F)
        a[:2] = [2, 1.25]
        seq = frozen_lf.select(g, a, r, k=4, **options(True, True, False))
        self.assertEqual(seq.tolist(), [0, 1, 5, 2])
        g.fill(1)
        r.fill(1)
        a[:4] = [2, 1.5, 1, .925]
        for base, rank, cover in MODES:
            seq = frozen_lf.select(g, a, r, k=3, **options(base, rank, cover))
            self.assertEqual(seq.tolist(), [0, 1, 3 if cover else 2])

    def test_direction_and_unclipped_distances(self):
        g = np.ones((N, N), F)
        g[:, 13] = 0
        np.fill_diagonal(g, 1)
        r = np.ones_like(g)
        a = np.zeros(N, F)
        # A directed column minimum wins the first step. Do not clip >1.
        g[13, 0] = np.nextafter(F(1), F(2))
        seq = frozen_lf.select(g, a, r, k=3, **options(True, True, False))
        self.assertEqual(seq.tolist(), [13, 1, 2])

    def test_budget_prefix_and_partial_ties(self):
        rng = np.random.default_rng(42)
        g, a, r = [rng.integers(0, 5, shape).astype(F) / F(4)
                   for shape in ((N, N), (N,), (N, N))]
        for mode in MODES:
            opts = options(*mode)
            seq = frozen_lf.select(g, a, r, **opts)
            np.testing.assert_array_equal(seq, reference(g, a, r, k=192, **opts))
            for k in (1, 2, 17):
                small = frozen_lf.select(lambda: g, lambda: a, lambda: r, k=np.int64(k), **opts)
                np.testing.assert_array_equal(small, seq[:k])
        one = np.ones_like(g)
        seq = frozen_lf.select(one, np.zeros(N, F), one, k=N, **options(True, True, False))
        np.testing.assert_array_equal(seq, np.arange(N))

    def test_reject_invalid(self):
        opts = options(False, False, True)
        for name in opts:
            with self.assertRaises(ValueError):
                frozen_lf.select(self.g, self.a, self.r, **{**opts, name: 1})
        for k in (0, -1, 577, True, np.bool_(True), 192.0):
            with self.assertRaises((TypeError, ValueError)):
                frozen_lf.select(self.g, self.a, self.r, k=k, **opts)
        for args in ((self.g.T, self.a, self.r), (self.g, self.a.astype(float), self.r),
                     (self.g, self.a[:-1], self.r), (self.g, self.a, None),
                     (self.g, self.a, self.r[:-1]), (self.g, self.a, np.full_like(self.r, np.nan))):
            with self.assertRaises(ValueError):
                frozen_lf.select(*args, **opts)


if __name__ == "__main__":
    unittest.main()
