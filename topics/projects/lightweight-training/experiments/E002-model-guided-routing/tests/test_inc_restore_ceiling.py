"""The two decompositions of S10 zero crossings must agree on both diagonals."""
from unittest import TestCase
import numpy as np

from e002.inc_restore_ceiling import split


class CeilingTest(TestCase):
    def test_fixed_displacement(self):
        u = np.array([[[-.15,.15],[-.1,-.2]]])
        d = np.array([[[.5,.8],[.2,.1]]])
        for anchor in (0,1):
            z = split(dict(u=u,d=d),anchor)
            np.testing.assert_array_equal(z["shift"],np.zeros((1,3)))
            np.testing.assert_array_equal(z["gap"],z["base"])
            np.testing.assert_array_equal(z["gap"],[[1,0,1]])

    def test_zero_is_not_a_win(self):
        u = np.array([[[0,1],[2,0]]])
        d = np.array([[[-1,0],[0,1]]])
        for anchor in (0,1):
            a = split(dict(u=u,d=d),anchor)
            np.testing.assert_array_equal(a["uu"],[[1,-1,2]])
            np.testing.assert_array_equal(a["dd"],[[0,1,-1]])
            np.testing.assert_array_equal(a["gap"],[[1,-2,3]])

    def test_changed_anchor_reallocates(self):
        u = np.array([[[-1,3],[1,1]]])
        d = np.array([[[2,3],[1,1]]])
        a,b = (split(dict(u=u,d=d),j) for j in (0,1))
        np.testing.assert_array_equal(a["gap"],b["gap"])
        self.assertFalse(np.array_equal(a["shift"],b["shift"]))
        self.assertTrue(np.array_equal(b["base"],np.zeros((1,3))))
        with self.assertRaises(Exception):
            split(dict(u=u*np.nan,d=d),0)
