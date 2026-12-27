import unittest
import numpy as np
from dose.regions import partition, distance_between


class Spots(unittest.TestCase):
    def test_bridge(self):
        a = np.zeros((1024, 1024), bool)
        a[20:25, 10:20] = True
        a[20:25, 24:34] = True
        a[90, 130] = True
        ids = np.flatnonzero(a)
        p = partition(ids)
        self.assertEqual(len(p["all8"]), 3)
        self.assertEqual(len(p["main"]), 2)
        self.assertEqual(distance_between(*p["main"]), 5)
        self.assertEqual(len(p["bridge5"]), 1)
        self.assertEqual(len(p["bridge5"][0]), 100)

    def test_components(self):
        a = np.zeros((1024, 1024), bool)
        a[30:40, 20:30] = True
        a[40:50, 30:40] = True
        p = partition(np.flatnonzero(a))
        self.assertEqual(len(p["main"]), 1)
        self.assertEqual(len(p["four"]), 2)

    def test_caps(self):
        ids = 10 * 1024 + np.arange(240)
        p = partition(ids)
        for k, size in [("ends", 80), ("quarter", 60), ("halves", 120), ("pca", 80)]:
            self.assertEqual([len(a) for a in p[k]], [size, size])
            self.assertEqual(len(np.intersect1d(*p[k])), 0)
            self.assertEqual(distance_between(*p[k]), 241 - 2 * size)
