import itertools
import unittest
import numpy as np
from scale.shapes import placements,shapes,supports,components,two


def connected(ix,n):
    frontier={ix[0]}
    while True:
        before=len(frontier)
        frontier|={i for i in ix if any(abs(i//n-j//n)+abs(i%n-j%n)==1 for j in frontier)}
        if before==len(frontier):
            return before==len(ix)


class Geometry(unittest.TestCase):
    def test_placements(self):
        self.assertEqual([len(shapes(k)) for k in range(1,7)],[1,2,6,19,63,216])
        for k in (2,3,6):
            expected={ix for ix in itertools.combinations(range(9),k) if connected(ix,3)}
            actual=placements(3,k)
            self.assertEqual(len(expected),len(actual))
            self.assertEqual(expected,set(map(tuple,actual)))
        self.assertEqual(placements(3,6,True).shape,(4,6))

    def test_optimum(self):
        for n in (3,4,5):
            x=np.random.default_rng(n).integers(0,11,size=(11,n*n)).astype(float)
            x[0]=0.
            loc=placements(n,3)
            valid=[sorted([*u,*v]) for u,v in itertools.combinations(loc,2) if set(u).isdisjoint(v)]
            all_sums=x[:,np.asarray(valid)].sum(-1)
            got=two(x,n)
            np.testing.assert_array_equal(np.take_along_axis(x,got,axis=1).sum(1),all_sums.max(1))
            for k in (2,6):
                all_opts=supports(x,n,k)
                for method,indices in all_opts.items():
                    root,span=components(indices,n)
                    for i,ix in enumerate(indices):
                        self.assertEqual(len(set(ix)),k)
                        self.assertEqual(connected(ix,n),len(set(root[i]))==1)
                        if method in ("rectangle","connected"):
                            self.assertTrue(connected(ix,n))
                        if method=="pair":
                            self.assertLessEqual(len(set(root[i])),2)
                    self.assertTrue((span>=1).all())

    def test_no_row_wrap(self):
        root,d=components(np.array([[2,3],[1,4]]),3)
        np.testing.assert_array_equal(root,[[0,1],[0,0]])
        np.testing.assert_array_equal(d,[3,1])


if __name__=="__main__":
    unittest.main()
