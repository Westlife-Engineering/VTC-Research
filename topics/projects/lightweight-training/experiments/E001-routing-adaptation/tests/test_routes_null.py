"""Synthetic CPU checks for one-support negative controls and blocked evaluation."""
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from lt.routes import Routes
from lt.routes_null import prepare_reference, null_evidence, controls, _alarm, _bootstrap


def fake():
    return dict(z=torch.randn(6, 7), hw=(2, 3), h16=torch.randn(6, 4, 16).bfloat16())


class TestNullMatch(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_naive_leave_out(self):
        q, ref = fake(), fake()
        r = F.normalize(ref["h16"].flatten(0, 1).float(), dim=1)
        x = F.normalize(q["h16"].flatten(0, 1).float(), dim=1)
        bank = prepare_reference(ref)
        expected = []
        for i, ri in enumerate(r):
            other = [rj for j, rj in enumerate(r) if j//4 != i//4]
            target = 1 - max(torch.dot(ri, rj) for rj in other)
            self.assertAlmostEqual(float(bank.other_cell[i]), float(target), places=6)
            expected.append(target)
        scores = []
        for query in x:
            sim = torch.stack([torch.dot(query, rj) for rj in r])
            match = int(sim.argmax())
            scores.append(max(0., float(1 - sim[match] - .5*expected[match])))
        oracle = torch.tensor(scores).reshape(6, 4).amax(1)
        pair = Routes(q, [ref])
        score, field = null_evidence(pair, bank)
        torch.testing.assert_close(field, oracle, atol=3e-7, rtol=0)
        torch.testing.assert_close(score, oracle.topk(2).values.mean())
        self.assertTrue(torch.equal(field, null_evidence(pair)[1]))
        self.assertTrue(torch.equal(field, controls(pair, bank)["null_ref"]))
        self.assertTrue((field <= controls(pair)["wide"]+1e-6).all())
        self.assertTrue((bank.other_patch <= bank.other_cell).all())

    def test_leave_patch_is_not_leave_cell(self):
        ref = fake()
        ref["h16"] = torch.eye(6)[:, None].expand(6, 4, 6)
        prepared = prepare_reference(ref)
        torch.testing.assert_close(prepared.other_patch, torch.zeros(24))
        torch.testing.assert_close(prepared.other_cell, torch.ones(24))
        pair = Routes(ref, [ref])
        score, field = null_evidence(pair, prepared)
        self.assertEqual(score, 0.)
        self.assertTrue(torch.equal(field, torch.zeros(6)))

    def test_duplicate_cells_and_ties(self):
        q, ref = fake(), fake()
        ref["h16"][1::2] = ref["h16"][::2]
        pair = Routes(q, [ref])
        maps = controls(pair)
        self.assertTrue((prepare_reference(ref).other_cell.abs() < 1e-6).all())
        torch.testing.assert_close(maps["wide"], maps["null_ref"], atol=1e-6, rtol=0)
        self.assertTrue(all(v.device == pair.z.device and v.dtype == torch.float32 for v in maps.values()))

    def test_identity_and_scope(self):
        q, r = fake(), fake()
        with self.assertRaisesRegex(ValueError, "different support"):
            null_evidence(Routes(q, [r]), prepare_reference(fake()))
        for refs in ([], [r, r]):
            with self.assertRaisesRegex(ValueError, "single support"):
                null_evidence(Routes(q, refs))
        with self.assertRaisesRegex(ValueError, "four-patch"):
            prepare_reference(dict(h16=torch.randn(1, 4, 16)))

    def test_blocked_threshold_and_product_resampling(self):
        categories = np.repeat(np.arange(24), 32)
        block = categories%4
        i = np.arange(768)%32
        visible, normal = i < 16, i >= 24
        tiny = i < 8
        s = np.arange(768, dtype=float)
        old = _alarm(s, block, normal)[1]
        s[block == 0] += 2000
        new = _alarm(s, block, normal)[1]
        self.assertEqual(new[0], old[0])
        self.assertNotEqual(new[1:], old[1:])
        self.assertFalse(_alarm(np.ones(768), block, normal)[0].any())
        values = {"null_ref":visible.astype(float), "wide":normal.astype(float)}
        hits = {"null_ref":visible, "wide":np.zeros(768, dtype=bool)}
        diff = _bootstrap(block, categories, visible, normal, tiny, values, hits, draws=64)
        np.testing.assert_allclose(diff["wide"]["tail"], [1, 1])
        np.testing.assert_allclose(diff["wide"]["tiny"], [1, 1])
