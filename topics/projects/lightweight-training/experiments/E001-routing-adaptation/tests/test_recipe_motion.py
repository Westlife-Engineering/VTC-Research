import unittest

import torch

from lt.recipe_motion import contrast, same


class RecipeMotion(unittest.TestCase):
    def point(self,x,y):
        return {"up.weight":torch.tensor([x],dtype=torch.float32),
                "down.weight":torch.tensor([y],dtype=torch.float32)}

    def test_parallel(self):
        v = contrast(self.point(4,6), self.point(0,0), self.point(5,6), self.point(3,3))
        self.assertAlmostEqual(v["ratio"],2)
        self.assertAlmostEqual(v["cosine"],1)
        self.assertAlmostEqual(v["along"],2)
        self.assertEqual(v["separation"],1)
        self.assertEqual((v["up"],v["down"]),(4,6))

    def test_independent(self):
        z = self.point(0,0)
        v = contrast(self.point(1,-2), z, self.point(2,1), z)
        self.assertEqual(v["cosine"],0)
        self.assertEqual(v["residual"],1)

    def test_reverse(self):
        z = self.point(0,0)
        v = contrast(self.point(-1,0), z, self.point(1,0), z)
        self.assertEqual(v["along"],-1)
        self.assertEqual(v["cosine"],-1)

    def test_common_start(self):
        z = self.point(0,0)
        same(z,z)
        self.assertRaises(ValueError,same,z,self.point(0,1))
        self.assertRaises(ValueError,contrast,z,z,z,z)
        self.assertRaises(ValueError,contrast,z,self.point(1,1),self.point(1,1),
                          {"other.weight":torch.tensor([0.])})
