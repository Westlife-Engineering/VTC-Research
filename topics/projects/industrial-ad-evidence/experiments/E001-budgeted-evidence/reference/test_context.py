import unittest
import torch

from reference.context import bounds, test as evaluate_patch
from reference.crops import square
from PIL import Image


class ContextTest(unittest.TestCase):
    def test_containment(self):
        image=Image.new("RGB",(1024,1024))
        for y in range(21):
            for x in range(19):
                win=(y,x)
                for side in (6,12,24):
                    top,left,dy,dx=bounds(win,side)
                    self.assertEqual((top+dy,left+dx),win)
                    self.assertTrue(0<=top<=24-side and 0<=left<=24-side)
                    self.assertTrue(0<=dy<=side-4 and 0<=dx<=side-6)
                    if side==6:
                        crop,start=square(image,win)
                        self.assertEqual(crop.size,(256,256))
                        self.assertEqual(start,dy)

    def test_padding(self):
        z=torch.eye(36)
        ref=z.clone()
        ref[[0,6]]=ref[[6,0]]
        score=evaluate_patch(z,ref[None],(9,9),6,1)
        self.assertGreater(float(score["center"][0]),.5)
        self.assertAlmostEqual(float(score["pad"][0]),0.)


if __name__=="__main__":
    unittest.main()
