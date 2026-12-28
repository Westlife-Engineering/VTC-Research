import unittest

import numpy as np

from lt import rotation_time as rt


class RotationTime(unittest.TestCase):
    def test_only_fixed_endpoints(self):
        rows = [dict(arch=a, mode=m, step=str(t)) for a,m,t in rt.CELLS]
        self.assertEqual(tuple(rt.endpoints(rows+[dict(rows[0],step="480"),dict(rows[0],mode="options")])),
                         rt.CELLS)
        for changed in (rows[:-1], rows+[rows[0]]):
            with self.assertRaises(ValueError):
                rt.endpoints(changed)

    def test_strict_and_native_differ(self):
        z = rt.decompose(dict(joint_strict=np.array([1, 1, 1, 0]), vis_alarm=np.array([0, 1, 1, 1]),
                              singles=np.array([0, 0, 1, 1])), np.ones(4, bool))
        for i,k in zip((0,1,3), ("miss", "attr_error", "tie_win")):
            np.testing.assert_array_equal(z[k], np.eye(4)[i])

    def test_orientation_and_shared_replay(self):
        data = {key:np.zeros(1) for key in rt.CELLS}
        data["t320","route_plus",576][:] = 1
        data["t320","replay",672][:] = 1
        data["m512","route_minus",672][:] = 1
        x = {m:v for a,m,v in rt.contrasts(data) if a == "interaction"}
        np.testing.assert_array_equal(x["route_mean_minus_replay"].ravel(), [.5, -1.5])
        np.testing.assert_array_equal(x["forward_minus_reverse"],
                                      x["route_plus_minus_replay"]-x["route_minus_minus_replay"])

    def test_paired_change_and_binary_transitions(self):
        w = rt.fc.product_matrix(["a","a","b","b"])
        v = np.array([[1.,0.,1.,1.], [0.,1.,1.,1.]])
        z = rt.estimate(v,w,True)
        self.assertLess(z["step576_lo"], z["step576_hi"])
        self.assertEqual((z["up"],z["down"],z["change_lo"],z["change_hi"]), (1,1,0.,0.))
        self.assertIsNone(rt.estimate(v,w,False)["up"])
