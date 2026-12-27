import unittest
import numpy as np
from mapfusion.area import pixel_set,covered
from mapfusion.factor import effects,center
from mapfusion.suppress import block,variants


class Area(unittest.TestCase):
    def test_brute(self):
        y,x=np.ogrid[0:1024,0:1024]
        ids=np.arange(1024**2)
        for n,a,b in [(20,0,1),(42,0,42**2-1),(56,3135,3135),(24,288,299),(48,48*15+1,48*15+3)]:
            def squared(j):
                yy,xx=divmod(j,n)
                return ((2*y+1)*n-1024*(2*yy+1))**2+((2*x+1)*n-1024*(2*xx+1))**2
            d=np.minimum(squared(a),squared(b)).ravel()
            want=np.lexsort((ids,d))[:8192]
            self.assertTrue(np.array_equal(pixel_set((a,b),n,8192),want))
            self.assertTrue(np.array_equal(pixel_set((b,a),n,512),want[:512]))
            self.assertEqual(covered([a,b],n,want[[10,512,1045]],[512,1024,8192]).tolist(),[1,2,3])

    def test_mask(self):
        for n in (42,48,56):
            ix=np.array([[0,n*n-1],[n,2*n-1]])
            for r in (0,32,64):
                b=block(ix,n,r)
                if r==0:
                    self.assertEqual(b.sum(),4)
                for _,a in variants(b,n):
                    self.assertTrue(np.array_equal(a.sum(1),b.sum(1)))
            self.assertEqual(center(np.array([0]),n,n)[0],0)

    def test_decomposition(self):
        rng=np.random.default_rng(17)
        for _ in range(100):
            a,b,c,d=rng.random((4,37))
            l,h,h0=rng.integers(2,size=(3,37))
            eff,j=effects(a,b*a,h,l,c,d*c,h0)
            np.testing.assert_allclose(j,a*(h+b*(l-h)),atol=1.e-14)
            reverse,r=effects(c,d*c,h0,l,a,b*a,h)
            for k in eff:
                np.testing.assert_allclose(eff[k],-reverse[k],atol=1.e-14)
