import unittest

import numpy as np

from handbook.panel import CHAPTERS, TITLES
from languageshift.design import KEYS, ZH, prompts
from languageshift.cross import prioritization
from languageshift.score import center, details, gap, pearson, transfer


class Shift(unittest.TestCase):
    def test_orthogonal_factors(self):
        for c,(a,b) in CHAPTERS.items():
            p = prompts(c)
            self.assertEqual(set(p),set(KEYS))
            for k,q in p.items():
                first,last = (a,b) if k[3]=="0" else (b,a)
                d = TITLES if k[2]=="E" else ZH
                head,x,y,tail = q.splitlines()
                self.assertEqual((x,y),("A. "+d[first]+".","B. "+d[last]+"."))
                self.assertEqual([head,tail],p[k[:2]+"E0"].splitlines()[::3])

    def test_restricted_ranking(self):
        x = np.array([[[2,2],[3,4]], [[5,6],[7,8]]])
        valid = x!=4
        kept = (x==3)|(x==8)
        result = prioritization(x,valid,kept)
        self.assertEqual(result["base"],7)
        self.assertEqual(result["lost"],5)
        self.assertEqual(result["within"],5)
        self.assertEqual(result["within_auc"],0)
        self.assertEqual(result["auc"],.3)
        self.assertIsNone(prioritization(x,valid,valid)["auc"])

    def test_constant_bias(self):
        rng = np.random.default_rng(17)
        x = rng.normal(size=(8,2,4))
        shifts = rng.normal(size=(8,2,1))
        y = x+shifts
        self.assertAlmostEqual(transfer(x,y)["centered_r"],1.)
        self.assertAlmostEqual(transfer(x,-y)["centered_r"],-1.)
        self.assertFalse(np.allclose(gap(x),gap(y)))
        np.testing.assert_allclose(gap(x),gap(x+shifts[:,:1]))
        self.assertIsNone(pearson(np.ones(2),np.arange(2)))

    def test_paired_null(self):
        rng = np.random.default_rng(31)
        x,y = rng.normal(size=(2,8,2,4))
        # Direct construction independent of vectorized gap().
        for z in [x,y]:
            expected = [[[(u-v)/2 for v in a[1]] for u in a[0]] for a in z]
            np.testing.assert_array_equal(gap(z),expected)
        a,b = (z-z.mean(2,keepdims=True) for z in (x,y))
        self.assertAlmostEqual(pearson(center(gap(x)),center(gap(y))),pearson(a,b))
        self.assertEqual(transfer(x,y)["pairs"],128)

    def test_direction_without_decision(self):
        z = np.ones((1,2,2,2))
        z[:,0] += 1
        p = np.zeros_like(z)
        stat,_ = details({("mean","1ZZ"):(z,p,p)},"mean","1ZZ")
        self.assertEqual([stat[k] for k in ("direction","hits","four","gap")],[4,4,0,.5])
        z[:] = 0
        stat,_ = details({("blind","1EE"):(z,p,p)},"blind","1EE")
        self.assertEqual(stat["direction"],0)


if __name__=="__main__":
    unittest.main()
