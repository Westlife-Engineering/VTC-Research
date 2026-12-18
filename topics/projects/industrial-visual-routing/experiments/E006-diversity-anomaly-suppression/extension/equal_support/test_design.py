"""Numerical checks for the P15 dose construction and LP certificates."""

import unittest

import numpy as np

from equal_support import design


class EqualSupport(unittest.TestCase):
    def test_exact_dose_and_lp_with_constant_cost(self):
        u = np.array([[0., .5, 1.]])
        c = np.full_like(u, .25)
        h = np.ones((3, 12))
        p, audit = design.distribution(u, c, h)
        self.assertEqual(p.shape, (1, 4, 7, 2, 3))
        dose = np.asarray(design.DOSES)
        expected_high = np.column_stack((1 - dose, np.ones(7), 1 + dose)) / 3
        for group in range(4):
            np.testing.assert_allclose(p[0, group, :, 0], expected_high, atol=1.e-15)
            np.testing.assert_allclose(p[0, group, :, 1], expected_high[:, ::-1], atol=1.e-15)
        np.testing.assert_allclose(audit['delta'], [1/3], atol=1.e-15)
        np.testing.assert_array_equal(audit['rank'], 1)
        lp = design.lp_bounds(u, c, h, 2 * audit['delta'])
        wanted = np.array([[[1., 2/3]] * 4])
        np.testing.assert_allclose(lp['primal_gap'], wanted, atol=1.e-12)
        np.testing.assert_allclose(lp['upper_bound'], wanted, atol=1.e-12)
        self.assertTrue(np.all(lp['upper_bound'] >= wanted - 1.e-14))

    def test_exact_lp_with_nonconstant_cost(self):
        u = np.array([[0., 1., 0.]])
        c = np.array([[0., .25, 1.]])
        h = np.ones((3, 12))
        p, audit = design.distribution(u, c, h)
        np.testing.assert_allclose(p @ c[0], c.mean(), atol=1.e-15)
        np.testing.assert_allclose(audit['delta'], [1/3], atol=1.e-15)
        lp = design.lp_bounds(u, c, h, 2 * audit['delta'])
        wanted = np.array([[[7/9, 2/3]] * 4])
        np.testing.assert_allclose(lp['primal_gap'], wanted, atol=1.e-12)
        np.testing.assert_allclose(lp['upper_bound'], wanted, atol=1.e-12)
        self.assertTrue(np.all(lp['upper_bound'] > wanted - 1.e-14))

    def test_common_ceiling_and_balance_with_19_endpoints(self):
        rng = np.random.default_rng(192)
        u = rng.integers(0, 7, size=(5, 19)) / 6
        c = rng.integers(0, 193, size=u.shape) / 192
        y = rng.normal(size=(32, 19))
        mu = y.mean(axis=0)
        levels = [i/8 for i in range(1, 8)] + [.95]
        cdf = (y[..., None] <= np.quantile(y, levels)).mean(axis=0)
        h = np.column_stack((np.ones(19), mu, mu**2, y.var(axis=0), cdf))
        p, audit = design.distribution(u, c, h)
        self.assertFalse(audit['degenerate'].any())
        self.assertTrue(np.all(p[:, :, :-1] > 0.))
        self.assertTrue(np.all(np.min(p[:, :, -1], axis=(1, 2, 3)) <= 1.e-15))
        for image in range(len(u)):
            expected_caps = []
            for group, width in enumerate(design.WIDTHS):
                constraints = np.column_stack((h[:, :width], c[image]))
                projection = constraints @ np.linalg.lstsq(constraints, u[image], rcond=1.e-11)[0]
                residual = u[image] - projection
                expected_caps.append(u[image] @ residual / (19 * np.max(np.abs(residual))))
                np.testing.assert_allclose((p[image, group, :, 0] - p[image, group, :, 1])
                                           @ h[:, :width], 0., atol=1.e-12)
            np.testing.assert_allclose(audit['group_delta'][image], expected_caps, atol=1.e-12)
        target = np.broadcast_to(audit['delta'][:, None, None] * np.asarray(design.DOSES), (5, 4, 7))
        np.testing.assert_allclose(audit['utility_gap'], 2 * target, atol=1.e-14)
        np.testing.assert_allclose(p.sum(axis=-1), 1., atol=1.e-14)
        np.testing.assert_allclose(p.mean(axis=-2), 1/19, atol=1.e-14)
        np.testing.assert_allclose(np.einsum('ngdse,ne->ngds', p, c) - c.mean(1)[:, None, None, None],
                                   0., atol=1.e-14)

        lp = design.lp_bounds(u, c, h, 2 * audit['delta'])
        self.assertTrue(np.all(lp['primal_gap'][:, :, 1] >= 2 * audit['delta'][:, None] - 1.e-9))
        self.assertTrue(np.all(lp['upper_bound'][:, :, 0] >= lp['upper_bound'][:, :, 1] - 1.e-9))
        for key in ('primal_equality_error', 'primal_bound_error', 'cost_error', 'nuisance_error',
                    'dual_stationarity_error', 'dual_bound_error', 'complementarity_error',
                    'raw_duality_gap', 'certificate_gap', 'coverage_error'):
            self.assertLess(np.max(np.abs(lp[key])), 1.e-9, key)

    def test_one_degenerate_group_resets_all_groups(self):
        u = np.array([[0., 1/6, .5, 1., 2/3, 0.]])
        c = np.array([[1., .5, .25, 0., .25, .75]])
        h = np.ones((u.shape[1], 12))
        h[:, 4] = u[0]
        p, audit = design.distribution(u, c, h)
        np.testing.assert_array_equal(audit['group_degenerate'], [[False, False, False, True]])
        self.assertTrue(np.all(audit['group_delta'][0, :3] > 0.))
        np.testing.assert_array_equal(audit['delta'], [0.])
        np.testing.assert_array_equal(p, 1 / u.shape[1])
        lp = design.lp_bounds(u, c, h, 2 * audit['delta'])
        self.assertTrue(np.all(lp['primal_gap'][0, :3] > 0.))
        np.testing.assert_allclose(lp['primal_gap'][0, 3], 0., atol=1.e-12)

    def test_redundant_almost_collinear_equalities(self):
        u = np.array([[1/6, 0., 1/3, 1/2, 2/3, 2/3, 1.]])
        c = np.array([[1., 0., 1., 0., 1., 0., 1.]])
        h = np.ones((u.shape[1], 12))
        h[:, 1] = 2 * c[0]
        h[:, 3] = c[0] + 1.e-12 * np.arange(c.shape[-1])
        p, audit = design.distribution(u, c, h)
        self.assertTrue(np.all(p >= 0.))
        lp = design.lp_bounds(u, c, h, 2 * audit['delta'])
        self.assertLess(lp['nuisance_error'].max(), 1.e-9)
        self.assertLess(lp['dual_stationarity_error'].max(), 1.e-9)

    def test_image_and_endpoint_order(self):
        u = np.array([[1., 2/3, 1/3, 0.], [1/6, .5, 5/6, 2/3]])
        c = np.array([[.5, .25, .75, 0.], [1., .75, 0., .5]])
        h = np.ones((4, 12))
        p, audit = design.distribution(u, c, h)
        perm = np.array([1, 3, 0, 2])
        q, perm_audit = design.distribution(u[::-1, perm], c[::-1, perm], h[perm])
        np.testing.assert_allclose(p[::-1][..., perm], q, atol=1.e-14, rtol=0)
        np.testing.assert_allclose(audit['delta'][::-1], perm_audit['delta'], atol=1.e-14, rtol=0)

    def test_replacement_cost_counts_cells_not_order(self):
        anchor = np.stack((np.arange(192), np.arange(192, 384)))
        selected = np.stack((anchor[:, ::-1], anchor.copy(), anchor[::-1]), axis=1)
        selected[0, 1, :3] = [200, 201, 202]
        selected[1, 1, -1] = 575
        actual = design.replacement_cost(selected, anchor)
        np.testing.assert_allclose(actual, [[0., 3/192, 1.], [0., 1/192, 1.]])
        selected[1, 1, -1] = selected[1, 1, -2]
        with self.assertRaisesRegex(ValueError, 'invalid cell set'):
            design.replacement_cost(selected, anchor)

    def test_reject_inconsistent_inputs_or_coverage(self):
        u = np.array([[0., 1., 0.]])
        c = np.array([[0., .25, 1.]])
        h = np.ones((3, 12))
        with self.assertRaisesRegex(ValueError, 'unit-range'):
            design.distribution(u, -c, h)
        with self.assertRaisesRegex(ValueError, 'expected u and c'):
            design.distribution(u, c, h[:, :-1])
        with self.assertRaisesRegex(ArithmeticError, 'failed to cover'):
            design.lp_bounds(u, c, h, [1.])


if __name__ == '__main__':
    unittest.main()
