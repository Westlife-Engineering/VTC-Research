"""B10 CPU tests with synthetic squared lengths only."""
import unittest
from unittest.mock import patch

import numpy as np

from e002 import inc_gram_completion as completion


H = np.eye(12) - 1. / 12


def linear(d):
    return H @ np.diag((d - d.sum() / 132.) / (1. - 2. / 12)) @ H


class GramCompletion(unittest.TestCase):
    def checked(self, d):
        g, y, steps = completion.solve(d)
        self.assertEqual((g.shape, y.shape), ((12, 12), (12,)))
        self.assertEqual((g.dtype, y.dtype), (np.float64, np.float64))
        self.assertIs(type(steps), int)
        errors = completion.certify(d, g, y)
        self.assertEqual(set(errors), {"diag_rel", "center_rel", "symmetry_rel",
                                       "psd_rel", "projection_rel", "gap_rel"})
        self.assertTrue(all(type(x) is float and 0. <= x <= 1e-9 for x in errors.values()), errors)
        return g, y, steps

    def test_matches_feasible_linear_solution(self):
        d = np.linspace(.4, 2., 12, dtype=np.float32)
        g, _, steps = self.checked(d)
        self.assertEqual(steps, 0)
        np.testing.assert_allclose(g, linear(d.astype(float)), atol=2e-15, rtol=0.)

    def test_negative_mode_cannot_just_be_clipped(self):
        d = np.array([.035] * 2 + [1.] * 10)
        w, v = np.linalg.eigh(linear(d))
        self.assertLess(w[0], -.01)
        clipped = (v * w.clip(min=0.)) @ v.T
        self.assertGreater(np.linalg.norm(clipped.diagonal() - d), .01)
        g, _, steps = self.checked(d)
        self.assertGreater(steps, 0)
        # The constrained solution saturates the small pair's PSD bound.
        # Within each group all other entries follow from zero row sums.
        expected = np.full((12, 12), -.007)
        expected[:2, :2] = .035
        expected[2:, 2:] = -(1. - .014) / 9
        np.fill_diagonal(expected, d)
        np.testing.assert_allclose(g, expected, atol=1e-11, rtol=0.)

    def test_irregular_diagonal_permutation_and_scale(self):
        d = np.array([.035, .012, .04, 1., .1, .05, 2., .8, 3., .1, .012, 1.])
        g, _, steps = self.checked(d)
        self.assertGreater(steps, 0)
        order = np.random.default_rng(7).permutation(12)
        for scale in (1e-200, 1e200):
            new, _, _ = self.checked(d[order] * scale)
            np.testing.assert_allclose(new / scale, g[np.ix_(order, order)], atol=1e-10, rtol=0.)

    def test_random_feasible_and_optimality_against_witness(self):
        rng = np.random.default_rng(42)
        for width in (1, 2, 10):
            for _ in range(32):
                rows = H @ rng.normal(size=(12, width))
                witness = rows @ rows.T
                g, _, _ = self.checked(witness.diagonal())
                # Necessary variational inequality for projection of 0.
                self.assertGreaterEqual(np.sum(g * (witness - g)), -1e-9 * np.sum(g ** 2))

    def test_polygon_equality(self):
        v = np.array([11.] + [-1.] * 11)
        g, _, _ = self.checked(v ** 2)
        np.testing.assert_allclose(g, np.outer(v, v), atol=1e-10, rtol=0.)

    def test_forged_certificates(self):
        d = np.ones(12)
        g, y, _ = self.checked(d)
        # This feasible matrix has the wrong objective despite exact diagonals.
        z = np.tile([1., -1.], 6)
        errors = completion.certify(d, np.outer(z, z), y)
        self.assertLess(max(errors[k] for k in ("diag_rel", "center_rel", "psd_rel")), 1e-12)
        self.assertGreater(min(errors["gap_rel"], errors["projection_rel"]), 1.)
        self.assertGreater(completion.certify(d, g, y * 0.)["projection_rel"], .1)
        g[0, 1] += .25
        self.assertGreater(completion.certify(d, g, y)["symmetry_rel"], .01)

    def test_rejects_invalid_and_nonconvergence(self):
        for d in (np.ones(11), np.ones((12, 1)), np.ones(12, complex),
                  *([x] + [1.] * 11 for x in (0., -1., 122., np.nan, np.inf))):
            with self.assertRaises(ValueError):
                completion.solve(d)
        with patch.object(completion, "_MAX_ITER", 0):
            with self.assertRaisesRegex(ValueError, "did not converge"):
                completion.solve([.035] * 2 + [1.] * 10)

    def test_unequal_polygon_boundary_and_interior(self):
        sides = np.arange(1., 12.)
        v = np.r_[sides.sum(), -sides]
        g, _, _ = self.checked(v ** 2)
        np.testing.assert_allclose(g, np.outer(v, v), atol=1e-7, rtol=0.)
        for margin in (1e-9, 1e-5, .1, .9):
            self.checked(np.r_[sides.sum() * (1. - margin), sides] ** 2)

    def test_uneven_lengths(self):
        rng = np.random.default_rng(43)
        for _ in range(64):
            sides = 10. ** rng.uniform(-3., 0., size=11)
            self.checked(np.r_[sides.max(), sides] ** 2)
