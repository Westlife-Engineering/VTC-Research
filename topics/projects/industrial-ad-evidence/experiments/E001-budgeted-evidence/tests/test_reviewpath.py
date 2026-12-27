import tempfile
import unittest
from pathlib import Path
import numpy as np
from reviewpath.cpu import Review
from reviewpath.live import style
from reservoir.scale_area import embed,pixels
from mapfusion.area import pixel_set


class ReviewPath(unittest.TestCase):
    def test_duplicate_grid(self):
        for n in (300,420):
            for loc in ((0,0),(1,n),(n-1,n*n-1),(n*n//2,n*n//2+2)):
                ref=pixel_set(loc,n,4096)
                np.testing.assert_array_equal(ref,pixels(embed(np.array(loc),n),4096))

    def test_top_k_anisotropy(self):
        with tempfile.TemporaryDirectory() as folder:
            run=Review(Path(folder))
            y,x=np.ogrid[:1024,:1024]
            idx=np.arange(1024**2)
            for n,a,b in ((1,0,0),(17,1,17),(23,22,506),(300,40495,40496),(630,62551,63182),(840,842,704752)):
                p,q=divmod(a,n)
                r,s=divmod(b,n)
                u,v=r-p,s-q
                if u==v==0:
                    v=1
                want="axis" if np.hypot(r-p,s-q)*1024/n>2*np.sqrt(2048/(2*np.pi)) else "circle"
                self.assertEqual(style([a,b],n,"inverse"),want)
                for name,dr,dc in (("axis",u,v),("normal",-v,u)):
                    # Direct reference over all original pixels in extended precision.
                    def score(t,h):
                        dy=((2*y+1)*n-(2*t+1)*1024).astype(np.longdouble)
                        dx=((2*x+1)*n-(2*h+1)*1024).astype(np.longdouble)
                        return 4*(dr*dr+dc*dc)*(dy*dy+dx*dx)-3*(dy*dr+dx*dc)**2
                    scores=np.minimum(score(p,q),score(r,s)).ravel()
                    keep=np.lexsort((idx,scores))[:8192]
                    for k in (1,512,2048,8192):
                        np.testing.assert_array_equal(run((a,b),n,name,k),keep[:k])
                        np.testing.assert_array_equal(run((b,a),n,name,k),keep[:k])
                np.testing.assert_array_equal(run((a,b),n,"circle",2048),pixel_set((a,b),n,2048))
            for loc,n,k in (([0,1],0,1024),([0,289],17,2048),([-1,0],3,101),([0,1],17,8193)):
                with self.assertRaises(ValueError):
                    run(loc,n,"axis",k)


if __name__=="__main__":
    unittest.main()
