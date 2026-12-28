"""Synthetic CPU unit checks for context matching, residual projection, and token replay."""
import json
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from lt.routes import Routes
from lt.routes_geometry import (_ring_affinity, _neighbors, _geometry, _nearest,
                                geometry_evidence, geometry_slot)
from lt.routes_geometry_residual import _projection, innovation_evidence, innovation_slot
from lt.routes_geometry_score import _budget
from lt.routes_geometry_audit import _control
from lt.routes_geometry_pairs import _bootstrap


def fake():
    return dict(z=torch.randn(256, 24).bfloat16(), h16=torch.randn(256, 4, 32).bfloat16(), hw=(16, 16))


class TestGeometry(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_ring_is_ordered_and_masked(self):
        q, r = [F.normalize(torch.randn(256, 10), dim=1) for _ in range(2)]
        ring = _neighbors((16, 16), q.device)
        result = _ring_affinity(q, r, ring)
        def context(x, i):
            y, z = divmod(i, 16)
            return torch.cat([x[a*16+b] if 0 <= a < 16 and 0 <= b < 16 else torch.zeros(10)
                              for a in range(y-1, y+2) for b in range(z-1, z+2) if (a, b) != (y, z)])
        for i, j in [(0, 3), (255, 0), (0, 255), (84, 83), (208, 101)]:
            expected = F.cosine_similarity(context(q, i), context(r, j), dim=0)
            torch.testing.assert_close(expected, result[i, j], atol=1e-6, rtol=0)
        q[0].zero_()
        self.assertTrue(torch.equal(_ring_affinity(q, r, ring)[0], result[0]))
        match, weight, mutual = _nearest(_ring_affinity(r, r, ring))
        torch.testing.assert_close(match, torch.arange(256))
        torch.testing.assert_close(mutual, torch.ones(256))
        torch.testing.assert_close(weight, torch.ones(256))

    def test_map_bounds_and_controls(self):
        routes = Routes(fake(), [fake()])
        maps = _geometry(routes, True)
        self.assertEqual(maps["wide"].tolist(), routes.wide)
        self.assertEqual(maps["global"].tolist(), routes.deviation)
        self.assertTrue((maps["geometry"] >= maps["wide"]-1e-6).all())
        self.assertTrue((maps["geometry"] <= maps["hard"]+1e-6).all())
        self.assertTrue((innovation_evidence(routes)[1] <= maps["wide"]+1e-6).all())
        for a in maps.values():
            self.assertTrue(torch.isfinite(a).all())

    def test_projection(self):
        u = torch.randn(9, 4, 7)
        ring = torch.randn(9, 1, 7)
        ring[0] = 0
        gap = .5*u.square().sum(-1)
        true = []
        for patches, mean in zip(u, ring[:, 0], strict=True):
            def energy(v):
                alpha = 0 if not mean.any() else (v @ mean / (mean @ mean)).clamp(0, 1)
                return .5*(v-alpha*mean).square().sum()
            true.append(max(energy(v) for v in patches))
        torch.testing.assert_close(_projection(gap, u, ring), torch.stack(true))
        self.assertTrue(torch.equal(_projection(gap, u, u), torch.zeros(9)))
        self.assertTrue(torch.equal(_projection(gap, u, -u), gap.amax(1)))

    def test_anchor_and_content(self):
        routes = Routes(fake(), [fake()])
        for get, slot in ((geometry_evidence, geometry_slot), (innovation_evidence, innovation_slot)):
            score, field = get(routes)
            torch.testing.assert_close(score, field.topk(2).values.mean())
            for k in (16, 64):
                result = slot(routes, k)
                idx = field.argsort(descending=True, stable=True)[:k].sort().values
                torch.testing.assert_close(idx, result["idx"])
                self.assertTrue(torch.equal(routes.z[idx], result["z"]))
                self.assertEqual(result["sources"], [[i] for i in idx.tolist()])
                json.dumps(result["meta"], allow_nan=False)
            with self.assertRaises(ValueError):
                slot(routes, 36)
            with self.assertRaises(ValueError):
                get(Routes(fake(), [fake(), fake()]))

    def test_budget_replacement(self):
        order = np.tile(np.arange(256), (2, 1))
        mask = np.zeros_like(order, dtype=float)
        mask[0, 0] = 1
        mask[1, -1] = 1
        pos = np.ones(2, dtype=bool)
        result = _budget(order[:, ::-1], order, 16, mask, np.arange(2), pos, pos)
        self.assertEqual(result["direct"]["replaced"], 16)
        self.assertEqual(result["reserve"]["replaced"], 4)
        self.assertEqual(result["direct"]["tiny_change"], dict(added=1, lost=1))
        self.assertEqual(result["reserve"]["tiny_change"], dict(added=1, lost=0))
        self.assertEqual(result["reserve"]["mass"], 1.)

    def test_count_matched_control(self):
        wide = np.arange(8)[None]
        selected = np.array([[0, 1, 4, 6, 2, 3, 5, 7]])
        masks = np.array([[0., 0., 0., 0., .5, .5, 0., 0.]])
        controls = _control(wide, selected, masks, 4)
        # Two of the four next-ranked positions touch the mask. Of six possible
        # equally likely two-position samples, only one misses both.
        np.testing.assert_allclose(controls["neither"], [[.5, 5/6]])
        np.testing.assert_allclose(controls["both"], [[.5, 1.]])

    def test_alarm_recalibration(self):
        category = np.repeat(np.arange(24), 32)
        block = category%4
        n = np.arange(768)%32 >= 24
        v = np.arange(768)%32 < 16
        flags = {"innovation": v, "geometry": v, "knn4": n, "wide": n}
        scores = {k: x.astype(float) for k, x in flags.items()}
        counts = {k:dict(visible=int((x & v).sum())) for k,x in flags.items()}
        pairs = _bootstrap(scores, flags, {"visible":v}, counts, category, block, n, 10)
        self.assertEqual(pairs["innovation"]["knn4"]["visible"]["ci"], [1., 1.])
