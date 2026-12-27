"""R115 synthetic CPU checks. No lookup, model, prompt or data dependencies."""
import copy
import json
import math
import unittest

import torch

import angular_rows as ar


def orthogonal(scale=1.):
    q = torch.zeros(ar.SHAPE, dtype=torch.bfloat16)
    n = torch.zeros_like(q)
    q[:, 0] = scale
    n[:, 1] = 1.
    return q, n


def substituted(rows, info, name, wrong):
    # A rehashed wrong transformation must still fail the independent oracle.
    changed = {**rows, name: rows[wrong]}
    receipt = copy.deepcopy(info)
    receipt["modes"][name] = info["modes"][wrong].copy()
    receipt["receipt_sha"] = ar._receipt(receipt)
    return changed, receipt


class AngularRows(unittest.TestCase):
    def test_known_rotations_and_bf16_rounding(self):
        q, n = orthogonal(10.)
        rows, info = ar.build(q, n)
        self.assertEqual(tuple(rows), ar.MODES)
        self.assertEqual(info["fallback"], 0)
        x = float(torch.tensor(10/math.sqrt(2), dtype=torch.bfloat16))
        self.assertEqual(x, 7.0625)
        self.assertEqual(rows["in"][0, :2].tolist(), [x, x])
        self.assertEqual(rows["out"][0, :2].tolist(), [x, -x])
        self.assertEqual(rows["double"][0, :2].tolist(), [0., -10.])
        self.assertTrue(torch.equal(rows["out"], rows["shift"]))
        result = ar.audit(q, n, rows, info)
        for k in rows:
            self.assertEqual(rows[k].dtype, q.dtype)
            self.assertTrue(rows[k].is_contiguous())
            self.assertEqual(info["modes"][k]["changed"], 576)
            self.assertEqual(result["modes"][k]["direction_checked"], 576)
            self.assertAlmostEqual(info["modes"][k]["angle_mean"],
                                   math.pi/(2 if k == "double" else 4), places=6)
        self.assertAlmostEqual(info["modes"]["out"]["norm_max"],
                               abs(math.sqrt(2)*x/10-1), places=6)
        self.assertGreater(info["modes"]["out"]["norm_mean"], 0.)
        self.assertEqual(info["modes"]["double"]["norm_max"], 0.)
        swapped, forged = substituted(rows, info, "out", "in")
        self.assertTrue(ar.check_info(forged))
        with self.assertRaises(ValueError):
            ar.audit(q, n, swapped, forged)

    def test_two_axis_shift_projects_and_rescales(self):
        q, n = orthogonal(5.)
        # At each destination the half-angle sine is 1/sqrt(5). At the
        # opposing source z has length 1 and a component along the local q.
        # A flat offset of 288 reads the wrong coordinates at the seam.
        cases = [(0, 300, 2), (23, 299, 4), (575, 275, 5)]
        for i, j, axis in cases:
            n[i, :2] = torch.tensor([3., 4.])
            q[j].zero_()
            q[j, 3] = 1.
            n[j].zero_()
            n[j, 0], n[j, axis] = 4., 3.
        rows, info = ar.build(q, n)
        self.assertEqual(info["fallback"], 0)
        for i, j, axis in cases:
            expected = torch.zeros_like(q[i])
            expected[0], expected[axis] = math.sqrt(20), -math.sqrt(5)
            self.assertTrue(torch.equal(expected, rows["shift"][i]))
            self.assertLess(rows["out"][i, 1].item(), 0)
            self.assertEqual(rows["shift"][i, 1].item(), 0.)
            self.assertEqual(rows["shift"][j, axis].item(), 0.)
            self.assertLess(rows["shift"][j, 1].item(), 0.)
        ar.audit(q, n, rows, info)
        wrong, evidence = substituted(rows, info, "shift", "out")
        self.assertTrue(ar.check_info(evidence))
        with self.assertRaises(ValueError):
            ar.audit(q, n, wrong, evidence)

    def test_common_fallback_and_weak_angles(self):
        q, n = orthogonal()
        q[0].zero_()
        q[0, 1] = -0.
        n[1].zero_()
        q[2:4, :2] = torch.tensor([3., 4.])
        n[2:4] = 2*q[2:4]
        n[3].neg_()
        q[4, 0] = 2.**-30
        # 305 supplies -e0 to cell 5, whose own direction is e0. The
        # reverse projection is nonzero and does not cause another fallback.
        q[305].zero_()
        q[305, 2] = 1.
        n[305].zero_()
        n[305, 0] = 1.
        n[6, 0], n[6, 1] = 1., 2.**-32
        n[7, 0], n[7, 1] = 1., 2.**-18
        rows, info = ar.build(q, n)
        flags = info["reason_rows"]
        self.assertEqual(flags["same_ray"], [2])
        self.assertEqual(flags["opposite_ray"], [3])
        self.assertEqual(flags["source"], [300, 301, 302, 303, 304, 306])
        self.assertEqual(flags["projected"], [5])
        self.assertEqual(flags["tangent"], [2, 3, 6])
        ids = list(range(7))+flags["source"]
        self.assertEqual(info["fallback_rows"], ids)
        for y in rows.values():
            self.assertTrue(torch.equal(y[ids].view(torch.uint8), q[ids].view(torch.uint8)))
            self.assertFalse(torch.equal(y[305], q[305]))
        proof = ar.audit(q, n, rows, info)
        self.assertEqual(proof["checked"], 576-len(ids))
        self.assertGreater(proof["modes"]["out"]["unresolved"], 0)

    def test_dense_repeat_and_integrity(self):
        rng = torch.Generator().manual_seed(42)
        q = torch.randn(ar.SHAPE, generator=rng).bfloat16()
        n = (q.float()+torch.randn(ar.SHAPE, generator=rng)).bfloat16()
        original = q.clone(), n.clone()
        rows, info = ar.build(q, n)
        again, same = ar.build(q.T.contiguous().T, n.clone())
        self.assertTrue(torch.equal(q, original[0]) and torch.equal(n, original[1]))
        self.assertEqual(json.loads(json.dumps(info, allow_nan=False)), same)
        self.assertTrue(all(torch.equal(rows[k], again[k]) for k in ar.MODES))
        proof = ar.audit(q, n, rows, info)
        self.assertEqual(proof["checked"], 576)
        self.assertTrue(all(v["angle_error_max"] <= ar.ANGLE_TOL for v in proof["modes"].values()))
        with self.assertRaises(ValueError):
            ar.check_info(dict(info, geometry_sha="a"*64))
        with self.assertRaises(ValueError):
            ar.audit(q, n.roll(1, 0), rows, info)
        rows["out"][0, 0] = 99.
        with self.assertRaises(ValueError):
            ar.audit(q, n, rows, info)

    def test_malformed_and_all_degenerate(self):
        q, n = orthogonal()
        for bad in (q.unsqueeze(0), q[:575], q[:, :-1], q.float()):
            with self.assertRaises(ValueError):
                ar.build(bad, n)
        n[9, 10] = float("nan")
        with self.assertRaises(ValueError):
            ar.build(q, n)
        rows, info = ar.build(q, q)
        self.assertTrue(all(torch.equal(y, q) for y in rows.values()))
        self.assertEqual(info["fallback"], 576)
        self.assertEqual(info["reasons"]["same_ray"], 576)
        self.assertEqual(ar.audit(q, q, rows, info)["checked"], 0)
        damaged = copy.deepcopy(info)
        damaged["fallback_rows"].pop()
        damaged["receipt_sha"] = ar._receipt(damaged)
        with self.assertRaises(ValueError):
            ar.check_info(damaged)


if __name__ == "__main__":
    unittest.main()
