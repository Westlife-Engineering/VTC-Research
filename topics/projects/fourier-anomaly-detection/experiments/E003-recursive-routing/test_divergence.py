"""R83 synthetic CPU tests. Requires the prebuilt divergence kernel."""
import json
import unittest

import numpy as np

import divergence as dv


N, K, F = 576, 192, np.float32


def swap_at(t):
    """Give every high-A row a unit distance, plus one contested unit slot."""
    h = t-1
    a = np.zeros(N, dtype=F)
    a[:h] = 2
    g = np.ones((N, N), dtype=F)
    g[:, :h+1] = 0.
    alt = g.copy()
    alt[:, h:h+2] = [1., 0.]
    order0 = np.arange(K, dtype=np.int64)
    order1 = order0.copy()
    order1[h] = h+1
    if t < K:
        order1[h+1] = h
    return g, a, g.copy(), alt, order0, order1


class Divergence(unittest.TestCase):
    def check(self, g, a, full, alt, order0, order1):
        args = g, a, full, alt, order0, order1
        for x in args:
            x.flags.writeable = False
        x, y, diag = dv.compare(*args, verify=True)
        cross = dv.cross(*args, verify=True)
        json.dumps([diag, cross], allow_nan=False)
        self.assertEqual((x.dtype, y.dtype), (np.int64, np.int64))
        self.assertEqual((len(set(x)), len(set(y))), (K, K))
        first = diag["first"]
        for key, changed, original, other in (("alt_once", x, order0, order1),
                                               ("full_once", y, order1, order0)):
            if first:
                np.testing.assert_array_equal(changed[:first], other[:first])
                self.assertGreaterEqual(diag[key+"_rank"], 2)
                self.assertLessEqual(diag[key+"_rank"], N-first+1)
                self.assertGreaterEqual(diag[key+"_gap"], 0.)
            rejoin = diag[key+"_rejoin"]
            if rejoin:
                self.assertGreater(rejoin, first)
                np.testing.assert_array_equal(changed[rejoin:], original[rejoin:])
            self.assertEqual(diag[key+"_final_diff"], len(set(changed)-set(original)))
        for key in ("full", "alt"):
            self.assertLessEqual(cross[key+"_outside"], cross[key+"_changes"])
            self.assertLessEqual(cross[key+"_changes"], K-first+1 if first else 0)
        return x, y, diag, cross

    def test_equal_orders_and_constant_remap(self):
        g, a, full, _, order, _ = swap_at(1)
        # An entirely flat residual uses the original base vector. Equal orders
        # must still be verified separately even when the matrices differ.
        x, y, diag, cross = self.check(g, a, full, np.ones_like(g), order, order)
        np.testing.assert_array_equal(x, order)
        np.testing.assert_array_equal(y, order)
        self.assertEqual(diag.pop("full_winner"), -1)
        self.assertEqual(diag.pop("alt_winner"), -1)
        self.assertFalse(any(diag.values()) or any(cross.values()))

    def test_first_middle_and_final_decision(self):
        for step in (1, 73, 191, 192):
            with self.subTest(step=step):
                args = swap_at(step)
                x, y, diag, cross = self.check(*args)
                np.testing.assert_array_equal(x, args[5])
                np.testing.assert_array_equal(y, args[4])
                self.assertEqual(diag["first"], step)
                self.assertEqual((diag["full_winner"], diag["alt_winner"]), (step-1, step))
                for key in ("alt_once", "full_once"):
                    self.assertEqual(diag[key+"_rank"], 2)
                    self.assertEqual(diag[key+"_gap"], 1.)
                    self.assertEqual(diag[key+"_rejoin"], step+1 if step < K else 0)
                    self.assertEqual(diag[key+"_max_diff"], 1)
                    self.assertEqual(diag[key+"_final_diff"], int(step == K))
                self.assertEqual(cross, dict(full_changes=1, alt_changes=1,
                                             full_outside=int(step == K), alt_outside=int(step == K)))

    def test_tied_forced_winner_and_unclipped(self):
        g, a, full, alt, order0, order1 = swap_at(1)
        a[1] = F(.5)
        _, _, diag, _ = self.check(g, a, full, alt, order0, order1)
        self.assertEqual(diag["alt_once_gap"], 0.)
        self.assertEqual(diag["alt_once_rank"], 2)
        self.assertEqual(diag["full_once_gap"], 2.)
        g, a, full, alt, order0, order1 = swap_at(1)
        g[:, 0] = np.nextafter(F(0), F(-1))
        g[:, 1:] = np.nextafter(F(1), F(2))
        _, _, diag, _ = self.check(g, a, full, alt, order0, order1)
        self.assertEqual(diag["alt_once_gap"], 1.+float(np.finfo(F).eps))

    def test_unadopted_proposals_count_each_time(self):
        # Original distances strictly decrease by column. Full chooses 0,1,...
        # On every such prefix alt proposes 575, never consumed on that path.
        g = np.tile(np.arange(N, dtype=F)/F(1024), (N, 1))
        a = np.zeros(N, F)
        alt = np.ones_like(g)
        alt[:, -1] = 0.
        original = np.arange(K, dtype=np.int64)
        other = np.r_[N-1, original[:-1]].astype(np.int64)
        _, _, diag, cross = self.check(g, a, g, alt, original, other)
        self.assertEqual(diag["alt_once_rank"], N)
        self.assertEqual(diag["alt_once_rejoin"], 0)
        self.assertEqual(cross["full_changes"], K)
        self.assertEqual(cross["full_outside"], K)
        self.assertEqual((cross["alt_changes"], cross["alt_outside"]), (1, 0))

    def test_random_coverage_and_symmetry(self):
        rng = np.random.default_rng(83)
        for tied in (False, True):
            if tied:
                g, full, alt = rng.integers(0, 6, size=(3, N, N)).astype(F)/F(5)
                a = rng.integers(0, 11, size=N).astype(F)/F(10)
            else:
                def gram():
                    z = rng.standard_normal((N, 41)).astype(F)
                    z /= np.linalg.norm(z, axis=1, keepdims=True)
                    return z@z.T
                g, full, alt = gram(), gram(), gram()
                a = rng.random(N, dtype=F)
            order0 = dv._route(g, a, full)[0]
            order1 = dv._route(g, a, alt)[0]
            x, y, diag, cross = self.check(g, a, full, alt, order0, order1)
            reverse = g, a, alt, full, order1, order0
            u, v, other = dv.compare(*reverse)
            np.testing.assert_array_equal(x, v)
            np.testing.assert_array_equal(y, u)
            for key in ("rank", "gap", "rejoin", "max_diff", "final_diff"):
                self.assertEqual(diag["alt_once_"+key], other["full_once_"+key])
            backward = dv.cross(*reverse)
            for key in ("changes", "outside"):
                self.assertEqual(cross["full_"+key], backward["alt_"+key])

    def test_false_natural_orders_and_bad_inputs(self):
        args = swap_at(73)
        wrong = args[4].copy()
        wrong[-2:] = wrong[-2:][::-1]
        for run in (dv.compare, dv.cross):
            # A faulty certificate after the fork and a pair of identical
            # but incorrect orders must both fail the real Track replay.
            for a, b in ((wrong, args[5]), (args[4], args[4]), (wrong, wrong)):
                with self.assertRaises(ValueError):
                    run(*args[:4], a, b)
            for i, invalid in ((0, args[0].T), (0, args[0].astype(float)), (1, args[1]-1),
                               (2, np.full_like(args[2], np.nan)), (3, args[3][:-1]),
                               (4, args[4].astype(np.int32)), (4, np.zeros(K, np.int64)),
                               (5, args[5]+N), (5, args[5][:-1])):
                changed = list(args)
                changed[i] = invalid
                with self.assertRaises(ValueError):
                    run(*changed)


if __name__ == "__main__":
    unittest.main()
