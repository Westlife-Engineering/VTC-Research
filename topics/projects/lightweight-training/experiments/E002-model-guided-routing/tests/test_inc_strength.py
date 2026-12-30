"""Exact checks of K2 product omission, resampling and menu direction."""
import unittest
import numpy as np

from e002.inc_strength import orientation, compare, project, stratum


class Strength(unittest.TestCase):
    def test_opposed(self):
        self.assertEqual(orientation([1.,0.]),"tie")
        self.assertEqual(orientation([1.,-1.]),"unstable")
        self.assertEqual(compare(orientation([3.,4.]),orientation([-3.,-4.])),"opposite")
        self.assertEqual(compare(orientation([3.,4.]),orientation([3.,.25])),"same")
        self.assertEqual(compare("unstable","-"),"unstable")

    def test_quadratic_projection_matches_direct(self):
        rng = np.random.default_rng(728)
        prod = list("abcdef")
        multi = np.array([[1]*6,[1,1,2,1,1,0],[2,0,1,2,1,0]])
        axis = rng.standard_normal((6,9))
        u = rng.standard_normal((2,6,9))
        u /= np.linalg.norm(u,axis=2,keepdims=True)
        src = ([0,0,1,2],[1,2,3,4])
        rows = [dict(p=p,q=q,labels=z,all=1) for p,q,z in
                [("a","b","x"),("a","b","x"),("a","b","y"),("c","d","x")]]
        des = stratum(rows,"all",prod,multi)
        ans,raw,diag = project(axis,u,tuple(np.array(x) for x in src),prod,des,multi)
        self.assertEqual(len(diag),2)
        for j,v in enumerate(multi):
            scalar = np.zeros(2)
            energy = np.zeros(2)
            for m,(a,b) in enumerate(zip(*src)):
                i,k = (prod.index(rows[m][x]) for x in ("p","q"))
                w = v.copy()
                w[i] = w[k] = 0
                d = w@axis
                d /= np.linalg.norm(d)
                weight = v[i]*v[k]*[.25,.25,.5,1][m]/(v[0]*v[1]+v[2]*v[3])
                scalar += weight*(u[:,a]@d)*(u[:,b]@d)
                energy += weight*((u[:,a]@d)**2+(u[:,b]@d)**2)/2
                np.testing.assert_allclose(raw[m],(u[:,a]*u[:,b]).sum(1),atol=1e-12)
            np.testing.assert_allclose(ans["parallel"][j],scalar,atol=1e-12)
            np.testing.assert_allclose(ans["energy"][j],energy,atol=1e-12)
            np.testing.assert_allclose(ans["raw"][j],scalar+ans["residual"][j],atol=1e-12)


if __name__=="__main__":
    unittest.main()
