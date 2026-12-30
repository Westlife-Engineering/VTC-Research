"""Check direction, missing strata and known small-product contrasts."""
import unittest
from itertools import product

import numpy as np

from e002.inc_diagnosis_stats import combine, compact, gate, comparisons
from e002.inc_factor import effects


class Factor(unittest.TestCase):
    def test_average_and_interaction(self):
        grid = {(a,q,t): np.array([a+2*q+4*t+10*a*q, 6.])
                for a,q,t in product((0,1),repeat=3)}
        terms = dict(effects(grid, "AQT"))
        self.assertEqual({k: x[0] for k,x in terms.items()},
                         dict(A=6.,Q=7.,T=4.,AQ=10.,AT=0.,QT=0.,AQT=0.))
        self.assertFalse(any(x[1] for x in terms.values()))
        del grid[0,1,0]
        with self.assertRaises(AssertionError):
            dict(effects(grid,"AQT"))

    def test_fixed_and_refit_supports(self):
        alert = np.array([[True,True,False]])
        fp = np.array([[False,False,True]])
        ok = [False,True,True]
        a = dict(loc=gate(alert,[True,True,True],ok),fp=(fp,np.ones(3,dtype=bool)))
        b = dict(loc=gate(np.array([[True,True,True],[True,False,True],[False,False,True]]),
                          [True,True,True],ok),fp=(~fp,np.ones(3,dtype=bool)))
        ab = combine(a,b)
        reps = np.array([[1,1,1],[1,2,0],[3,0,0]])
        good = np.ones(3,dtype=bool)
        rates = compact(ab,reps,good)
        np.testing.assert_allclose(rates["fp"][0],[1,1,1])
        np.testing.assert_allclose(rates["loc"][0],[.5,0,np.nan])
        np.testing.assert_allclose(compact(a,reps,good)["loc"][0],[.5,1,np.nan])
        b["loc"][1][0] = True
        with self.assertRaises(AssertionError):
            combine(a,b)

    def test_both_directions_include_ties(self):
        samples = {}
        for arm,bits in (("x",[1,1,0]),("y",[0,1,1])):
            samples["batch","joint",10,arm,"m"] = {
                "metric":(np.array([2/3,0.,1.]),np.array(bits,dtype=bool),np.ones(3,dtype=bool))}
        pair, = [c for c in comparisons(samples,["x"]) if c["reference"]]
        self.assertEqual((pair["arm"],pair["added"],pair["dropped"],pair["lo"],pair["hi"]),
                         ("y",1,1,0.,0.))
