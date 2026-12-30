"""N1. Degenerate colors, tiny changes and weighting of camera groups."""
import unittest
import numpy as np

from e002 import inc_photometry as p


class Photometry(unittest.TestCase):
    def test_constant(self):
        x=np.zeros((672,672,3),np.uint8)
        a=p.moments(x)
        x[:,:,0]=3
        rms,off=p.offsets(p.moments(x),a)
        np.testing.assert_allclose(rms,[np.sqrt(3),0])
        np.testing.assert_allclose(off,[[3,0,0],[0,0,0]])
        x[:28,:28,:]=255
        np.testing.assert_allclose(p.offsets(p.moments(x),a)[0],rms)

    def test_contrast(self):
        x=np.full((672,672,3),20,np.uint8)
        a=p.moments(x)
        x[::2]+=6
        x[1::2]-=6
        rms,_=p.offsets(p.moments(x),a)
        np.testing.assert_allclose(rms,[0,np.log(7)])

    def test_order_and_ties(self):
        n=np.array([1.,2.,2.])
        v=np.array([3.,2.,1.])
        d=p.comparisons(v,n,{"up":n,"down":-n,"zero":np.zeros(3)})
        self.assertAlmostEqual(d["paired"],.5)
        self.assertAlmostEqual(d["up"],5/6)
        self.assertAlmostEqual(d["down"],1/6)
        self.assertAlmostEqual(d["zero"],.5)
        self.assertAlmostEqual(d["auc"],5.5/9)

    def test_equal_camera(self):
        rows=[dict(support=s,product=str(t),camera=str(c),level_v=1.,level_n=float(c==0),
                   contrast_v=0.,contrast_n=0.,**{a:1. for a in p.ARMS})
              for t in range(18) for s in p.SUP for c in range(5) for _ in range(1+c)]
        main,product,detail=p.aggregate(rows)
        d={z["metric"]:z for z in main if z["factor"]=="level" and z["support"]=="R1"}
        self.assertAlmostEqual(d["auc"]["value"],.9)
        self.assertGreater(d["auc"]["by_count"],.9)
        self.assertEqual(d["g16"]["cameras"],72)
        self.assertEqual(d["g16"]["value"],.5)
        self.assertEqual(d["auc"]["lo"],d["auc"]["hi"])
