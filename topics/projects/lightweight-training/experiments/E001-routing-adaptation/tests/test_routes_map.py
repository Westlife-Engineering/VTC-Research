"""Controlled correspondences and label-independent raster geometry."""
import unittest

import numpy as np
import torch

from lt.routes import Routes
from lt.routes_map import all_maps, spatial_evidence, summarize
from lt.routes_map_mix import mix_evidence, mix_maps
from lt.routes_map_score import auc, fields


def image(x):
    return dict(z=torch.zeros(len(x), 8), h16=x, hw=(1, len(x)))


class EvidenceTest(unittest.TestCase):
    def test_natural_shift(self):
        x = torch.eye(4)[:, None, :].repeat(1, 4, 1)
        q, r = image(x), image(x.roll(2, dims=0))
        run = Routes(q, [r])
        maps = all_maps(run)
        self.assertEqual(maps["global"].tolist(), run.deviation)
        self.assertEqual(maps["global"].tolist(), [1.]*4)
        self.assertEqual(maps["wide"].tolist(), [0.]*4)
        self.assertTrue(torch.equal(maps["wide"], mix_maps(run)["wide"]))
        with self.assertRaises(ValueError):
            spatial_evidence(Routes(q, [r, r]), "wide")

    def test_directed(self):
        x = torch.eye(2)[[0, 0, 0, 0]][:, None, :].repeat(1, 4, 1)
        y = x.clone()
        y[1, 2] = torch.tensor([0., 1.])
        for first, second, key in ((y, x, "excess"), (x, y, "missing")):
            maps = all_maps(Routes(image(first), [image(second)]))
            self.assertEqual(maps[key].tolist(), [0., 1., 0., 0.])
            self.assertEqual(float(summarize(maps["bilateral"])), .5)

    def test_arc(self):
        ref = torch.eye(8).reshape(2, 4, 8)
        q = ref.clone()
        q[0, 0] = ref[0, 0] + ref[1, 1]
        run = Routes(image(q), [image(ref)])
        maps = mix_maps(run)
        self.assertGreater(float(maps["wide"][0]), .29)
        self.assertLess(abs(float(maps["arc"][0])), 1e-6)
        self.assertTrue(torch.equal(mix_evidence(run)[1], maps["arc"]))

    def test_metric(self):
        field = np.zeros((4, 256), dtype=np.float32)
        field[np.arange(4), [119, 120, 135, 136]] = 1
        loc, conf = fields(field)
        self.assertEqual(loc.tolist(), [0, 1, 2, 3])
        self.assertEqual(conf["top"].tolist(), [.5]*4)
        self.assertEqual(auc(np.array([1, 2]), np.array([1, 0])), .875)
