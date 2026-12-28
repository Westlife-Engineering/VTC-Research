"""Synthetic exact identities and drift checks for DScale10c."""
import hashlib
import unittest

import numpy as np

from lt import tilt_identity as ti


class TestIdentity(unittest.TestCase):
    def test_center_preserves_ties(self):
        idx = np.repeat([0,1],3)
        z = np.array([0,0,1,100,100,101.])
        c,r,k = ti.parts(z,idx)
        self.assertTrue(np.array_equal(r[:3],r[3:]))
        np.testing.assert_array_equal(c+r,k*z)
        with self.assertRaises(ValueError):
            ti.parts(z[1:],idx[1:])
        with self.assertRaises(ValueError):
            ti.parts(np.full(6,np.nan),idx)

    def test_symmetric_paths(self):
        args = [np.array([v]) for v in (.75,.25,.75,.5)]
        forward = ti.decomposition(*args)
        reverse = ti.decomposition(*(args[i] for i in (1,0,3,2)))
        self.assertEqual(forward["center"][0],.375)
        self.assertEqual(forward["residual"][0],.125)
        for key in ("raw","center","residual"):
            self.assertEqual(forward[key],-reverse[key])

    def test_pair_resampling(self):
        p = np.repeat([0,1,2],2)
        y = np.tile([True,False],3)
        scores = np.array([3.,1.,2.,2.,1.,3.])
        reps = np.array([[1.,1.,1.],[2.,0.,1.]])
        values, _, _ = ti.evaluate(p,y,~y,scores,reps,ti.pd.weights(np.array([True,False,False]),1))
        self.assertEqual(values["within"][1],2/3)
        self.assertEqual(values["within_squared"][1],4/5)
        self.assertEqual(values["across"][1],.5)
        self.assertEqual(values["all"][1],6/9)

    def test_pure_shifts_and_residual_changes(self):
        names = [f"p{i:02}" for i in range(24)]
        rows = [dict(group_id=i,object_id=i,view_id=i,category=names[i//24],
                     visibility=("visible","visible","normal","invisible")[i%4]) for i in range(576)]
        groups = dict(H=names[:9],L=names[9:])
        z = np.tile([1.,1.,0.,0.],144)
        shift = np.repeat(np.arange(24),24)*2
        data = {(a,m):s for a in ti.NETS for m,s in zip(ti.ARMS,(z,z+shift,1-z))}
        obs, effects, _, _ = ti.analyze(rows,data,groups,draws=20)
        self.assertEqual(len(obs),108)
        for r in effects:
            if r["contrast"] == "soften_minus_sharpen":
                self.assertEqual(r["raw"],r["center"])
                self.assertEqual(r["centered"],0.)
                self.assertEqual(r["residual"],0.)
                if r["scope"] == "all":
                    self.assertAlmostEqual(r["raw"],23/48,places=14)
            if r["contrast"] == "soften_minus_new":
                self.assertEqual(r["raw"],r["residual"])
                self.assertEqual(r["center"],0.)
                if r["scope"] == "within":
                    self.assertEqual(r["raw"],1.)

    def test_replay(self):
        sha = hashlib.sha256(b"a,b\n1,2\n").hexdigest()
        ti.replay([dict(a=1,b=2)],sha)
        with self.assertRaises(ValueError):
            ti.replay([dict(a=2,b=1)],sha)


if __name__ == "__main__":
    unittest.main()
