import unittest

import numpy as np
import torch

from reference.pilot import heatmap, means, visual
from reference.regions import Match, rows


class DirectTest(unittest.TestCase):
    def test_means(self):
        x = torch.arange(576).reshape(-1,1)
        self.assertEqual(means(x)[0,0], 12.5)
        self.assertEqual(means(x)[-1,0], 562.5)
        self.assertTrue(torch.equal(means(x), means(x[None])[0]))

    def test_support(self):
        x = torch.randn(576,24)
        bank = torch.stack([x,x])
        sim = heatmap(x,bank)
        self.assertLess(float(sim.abs().max()), 1e-5)
        a, b = (rows(t) for t in [(0,0),(4,6)])
        ring = Match(1,0,0,0.)
        scores = visual(x,bank,sim,a,b,{"ring":ring},[ring])
        self.assertLess(max(abs(s) for s in scores.values()), 1e-5)
        x[b] *= -1
        scores = visual(x,bank,heatmap(x,bank),a,b,{"ring":ring},[ring])
        self.assertGreater(scores["search"], .1)
        self.assertLess(abs(scores["stop"]), 1e-5)
        self.assertAlmostEqual(scores["search"],scores["dense"])
