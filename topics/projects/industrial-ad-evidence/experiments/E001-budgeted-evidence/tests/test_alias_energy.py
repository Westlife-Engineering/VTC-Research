"""Exact RGB energy accounting in controlled treatments."""
import unittest
import numpy as np
from samplingnull.intervention import reduce_energy,energy,changes,render
from PIL import Image


class Match(unittest.TestCase):
    def test_energy(self):
        rng = np.random.default_rng(109)
        a = rng.integers(-48,49,(18,5,3),dtype=np.int16)
        d = int(energy(a))
        for target in (0,5,d//100,d//2,d-1,d):
            b = reduce_energy(a,target)
            self.assertLessEqual(abs(int(energy(b))-target),48)
            self.assertTrue(np.all(abs(b)<=abs(a)))
            self.assertTrue(np.all(b*a>=0))
        blank = np.zeros((1,1,3),dtype=np.int16)
        self.assertFalse(np.any(reduce_energy(blank,0)))

    def test_shared(self):
        a = np.full((1024,1024,3),127,np.uint8)
        b,c = a.copy(),a.copy()
        b[504:536,512] = 170
        c[504:536,512] = 148
        c[504:536:2,512] = 106
        obs = [render(Image.fromarray(v)) for v in (a,b,c)]
        for bg,res,method,out,count,sat in changes(obs[0],obs[1:]):
            if method=="l2":
                self.assertLessEqual(abs(int(count[0]-count[1])),43)
            if method=="common":
                d = out.astype(int)-obs[0][bg]
                np.testing.assert_array_equal(abs(d[0]),abs(d[1]))
            if method=="native" and bg==res:
                np.testing.assert_array_equal(out,np.stack([obs[1][bg],obs[2][bg]]))
