"""Synthetic DScale5d tests. No archived predictions needed."""
import unittest

import numpy as np

from lt import large_stream as ls


class StreamTest(unittest.TestCase):
    def test_log_odds_and_ce_partition(self):
        z = np.array([[ls.alarm({"No": 3, "Yes": 3}),
                       ls.alarm({"x": 1000, "no-visible-defect": 1000, "y": 1000})]])
        np.testing.assert_allclose(z, [[0., np.log(2)]])
        np.testing.assert_allclose(ls.binary(z, np.array([True])) + [[0., np.log(2)]], np.log([[2., 3.]]))
        np.testing.assert_allclose(ls.binary(z, np.array([False])), np.log([[2., 3.]]))

    def test_exposure(self):
        x = ls.excess(np.array([[2, 1], [6, 3]]), np.array([[2, 0], [2, 1]]))
        np.testing.assert_allclose(x, [[1., -.25], [-1., .25]])

    def test_recenter_and_no_future_fit(self):
        x = np.tile([1., -1., 0.], (5,1)) + np.arange(5)[:,None]
        y = 2*x + 4
        y[3:] *= -7
        draws = np.array([[1,1,1], [1,2,0]])
        fit, slope, xc = ls.slopes(x,y,draws)
        np.testing.assert_allclose(fit, 2.)
        np.testing.assert_allclose(slope[:,3:], -14.)
        np.testing.assert_allclose(xc[1,:,0], 4/3)
        with self.assertRaises(ValueError):
            ls.slopes(x,y,np.array([[0,0,3]]))

    def test_weights(self):
        x = np.tile([1., -1., 0.], (5,1))
        y = np.tile([2., 0., 3.], (5,1))
        draws = np.array([[1,1,1],[0,1,2]])
        np.testing.assert_allclose(ls.slopes(x,y,draws)[0], [1.,3.])

    def test_exclude_current_revisit(self):
        group = np.array([0,1,1,0])
        keep = np.ones((5,4), dtype=bool)
        keep[1,0] = False
        z = np.zeros((6,4,3))
        z[2:,0,:] = 100
        np.testing.assert_allclose(ls.movement(z,group,keep), 0.)
        keep[1,3] = False
        with self.assertRaises(ValueError):
            ls.movement(z,group,keep)

    def test_removal_sign(self):
        z = np.ones((2,3))
        shifts = np.array([[1.,1.], [0.,0.]])
        weights = np.array([[1.,0.], [0.,1.]])
        positive = np.array([True, False])
        np.testing.assert_allclose(ls.correction(z,positive,weights,shifts),
                                   [np.logaddexp(0.,-1.)-np.log(2), 0.])
        np.testing.assert_allclose(ls.correction(z,positive,weights[:,::-1],shifts),
                                   [np.logaddexp(0.,1.)-np.log(2), 0.])

    def test_posthoc_residual(self):
        ce = -np.log(np.array([.1, .9, .9, .1]))
        np.testing.assert_allclose(ls.vis_residual(ce, np.array([True, False, True, False])),
                                   [.9, -.1, .1, -.9])

    def test_posthoc_auc(self):
        p = np.array([0,1]*8)
        v = np.arange(16) < 8
        z = np.zeros((2,16,3))
        z[0,:8,:] = 1.
        z[:,p==0] -= 9.
        np.testing.assert_allclose(ls.ranking(z,p,v), [[1.,1.],[.5,.5]])
        with self.assertRaises(ValueError):
            ls.ranking(z,p,~(p==0))

    def test_posthoc_balanced_fold(self):
        p = np.zeros(8, dtype=int)
        v, normal = np.arange(8) < 4, np.arange(8) >= 6
        z = np.zeros((2,8,3))
        z[1,0,:] = 4.
        # A perturbed example never receives its own correction. When estimating
        # the shift on it, all held-out scores are zero and become -1.
        correction = ls.split_adjustment(z,p,v,normal)
        expected = (np.log(2.) - .5*(np.logaddexp(0.,1.)+np.logaddexp(0.,-1.))) / 2
        np.testing.assert_allclose(correction, expected)
        z[1] = 2.
        np.testing.assert_allclose(ls.split_adjustment(z,p,v,normal),
                                   np.diff(ls.binary(z,v).mean(axis=(1,2)))[:,None])

    def test_posthoc_leave_product_out(self):
        draws = np.array([[2,1,0], [1,1,1]])
        out = ls.other_adjustment(np.array([1.,2.,3.]), draws)
        np.testing.assert_allclose(out, [[2.,1.,4/3],[2.5,2.,1.5]])

    def test_fold_and_partition(self):
        p = np.array([0,0,1,1,2,2])
        x = np.tile([1., -1., 0.], (5,1))
        x[3:] *= -1.5
        z = np.zeros((6,6,3))
        z[1:] = np.cumsum(x[:,p], axis=0)[:,:,None]
        visible = np.array([True,False]*3)
        ce = ls.binary(z, visible)
        ce[4,0,1] += 3.
        predictors = (x,np.ones((5,6),dtype=bool),np.ones(5))
        draws = np.array([[1,1,1],[0,2,1]], dtype=float)
        rows = list(ls.report("M","camera",predictors,p,visible,draws,zip(z,ce),np.ones((5,96,3))))
        self.assertEqual(rows[3]["start"], 960)
        self.assertAlmostEqual(rows[3]["type"], 3./18.)
        for row in rows:
            self.assertAlmostEqual(row["fit"], 1.)
            self.assertAlmostEqual(row["removed"], row["gate"])
            self.assertAlmostEqual(row["change"], row["gate"] + row["type"] + row["loc"])


if __name__ == "__main__":
    unittest.main()
