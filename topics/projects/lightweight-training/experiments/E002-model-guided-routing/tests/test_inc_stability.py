"""Synthetic checks for the CPU-only support diagnostics."""
import unittest

import numpy as np
from e002.inc_stability import (auc, centered, concentration, keyed, refit,
                                transitions, verify_folds)


class SupportStability(unittest.TestCase):
    def test_matched(self):
        z = transitions(np.array([1,1,0,0],bool),np.array([1,0,1,0],bool))
        self.assertEqual(z, dict(n=4,R1=2,R2=2,both=1,either=3,only_R1=1,only_R2=1))
        with self.assertRaises(ValueError):
            keyed([1,1],lambda i:i)

    def test_holdout(self):
        # Every copy of the held product must be excluded, including duplicates.
        g = np.tile(np.repeat(np.arange(3), 5),2)
        batch = np.repeat([1,2],15)
        w = np.array([[1,1,1],[0,2,1],[1,0,2]])
        n = np.array([4,4,1,0,2, 0,1,7,2,4, 0,1,2,4,5]*2)+batch*12
        for t in (5,10):
            got = refit(n,g,batch,w,t)
            for j, weights in enumerate(w):
                for i,group in enumerate(g):
                    idx = (g != group) & (batch == batch[i])
                    donor = sorted(np.repeat(n[idx],weights[g[idx]]), reverse=True)
                    self.assertEqual(got[j,i], donor[len(donor)*t//100])

    def test_ties(self):
        rows = [dict(product=c,n="1",v="1",t10="1",hit10="0",fp10="0") for c in "ab"]
        self.assertEqual(verify_folds(rows,10),dict(a=1.,b=1.))
        rows[0]["fp10"] = "1"
        with self.assertRaises(ValueError):
            verify_folds(rows,10)
        self.assertEqual(auc(np.array([0,1]),np.array([0,1])),.5)

    def test_geometry(self):
        self.assertEqual(concentration([23,24]),0.)
        self.assertEqual(concentration([0,1,24,25]),.5)
        with self.assertRaises(ValueError):
            concentration([0,0])
        np.testing.assert_allclose(centered(np.array([4,2,6,10]),np.array([1,1,0,0])),[1,-1,-2,2])


if __name__ == "__main__":
    unittest.main()
