"""CPU-only synthetic V4 operator and witness checks."""
import copy
import json
import math
import unittest

import torch

from e002 import inc_magnitude_op as op
from e002.runlog import tensor_digest


def cells_for(windows):
    return [i for i in range(576) if 6*(i//96)+(i%24)//4 in windows]


CELLS = cells_for({0, 35})


def trial(cells=CELLS):
    g = torch.Generator().manual_seed(42)
    x = torch.randn(len(cells), 3584, generator=g).bfloat16()
    y = (.7*x.float() + .3*torch.randn(x.shape, generator=g)).bfloat16()
    return x, y


def amplitude(x, y):
    return float((y.float() - x.float()).abs().mean())


def norm(x):
    return x.square().sum(1, keepdim=True).sqrt()


def tangent(x, e):
    return x - (x*e).sum(1, keepdim=True)*e


def angle(x, e):
    return torch.atan2(norm(tangent(x, e)), (x*e).sum(1, keepdim=True))


class TestMagnitude(unittest.TestCase):
    def test_independent_scalar_targets_and_doses(self):
        x, y = trial()
        before = tensor_digest(x), tensor_digest(y)
        delta, amp = -.239, amplitude(x, y)
        outputs, witness = op.build(x, y, CELLS, delta, amp)
        self.assertEqual(before, (tensor_digest(x), tensor_digest(y)))
        self.assertEqual(set(outputs), set("hbfd"))
        witness = json.loads(json.dumps(witness, allow_nan=False))
        self.assertEqual(witness["roll"], 1792)
        self.assertEqual(witness["columns"], 3584)
        self.assertEqual(witness["radial_rows"], 0)
        doses = op.validate(witness, CELLS, *before, delta, amp)
        self.assertEqual(set(doses), set("xrhbfd"))
        a, r = x.double(), y.double()
        e = r/norm(r)
        # Use a single Gram-Schmidt pass on the unnormalized tangent of
        # x-y and explicit swapped channel blocks, independent of op.build.
        t = tangent(a-r, e)
        roll = torch.cat((t[:, 1792:], t[:, :1792]), dim=1)
        w = tangent(tangent(roll, e), t/norm(t))
        for arm, z in dict(x=x, r=y, **outputs).items():
            with self.subTest(arm=arm):
                rate = {"x": 0., "r": 1.}.get(arm, math.exp(-.239/2 if arm in "hb" else -.08))
                target = (1-rate)*a + rate*r
                ideal = target if arm not in "bd" else target + (1-rate)*(norm(t)*w/norm(w) - t)
                self.assertTrue(torch.equal(ideal.bfloat16(), z))
                self.assertEqual(z.dtype, torch.bfloat16)
                self.assertEqual(doses[arm]["sha"], tensor_digest(z))
                actual = z.double()
                d = norm(actual-r)
                expected = {"lambda": rate, "A": amplitude(x, z), "dose2": (actual-r).square().sum(),
                            "changed_rows": (z != y).any(1).sum(), "changed_x_rows": (z != x).any(1).sum(),
                            "angle_mean": angle(actual, e).mean(), "l2_mean": d.mean(),
                            "norm_mean": norm(actual).mean(), "l2_error_max": (d-norm(target-r)).abs().max(),
                            "angle_error_max": (angle(actual, e)-angle(target, e)).abs().max(),
                            "norm_error_max": (norm(actual)/norm(target)-1).abs().max()}
                for k, value in expected.items():
                    self.assertAlmostEqual(doses[arm][k], float(value), places=9, msg=k)
                self.assertLess(doses[arm]["pre_error_max"], 1.e-12)

    def test_blind_keeps_radial_and_rotates_tangent(self):
        x, y = (torch.zeros(len(CELLS), 3584, dtype=torch.bfloat16) for _ in range(2))
        y[:, 0] = 4
        x[:, 0], x[:, 1] = 2, 6
        out, _ = op.build(x, y, CELLS, 2*math.log(2), amplitude(x, y))
        h, b = out["h"], out["b"]
        self.assertTrue((h[:, 0] == 3).all() and (b[:, 0] == 3).all())
        self.assertTrue((h[:, 1] == 3).all() and (b[:, 1793] == 3).all())
        self.assertEqual(h.count_nonzero(), 2*len(CELLS))
        self.assertEqual(b.count_nonzero(), 2*len(CELLS))
        self.assertFalse(torch.equal(b-y, y-h))

    def test_sign_and_fixed_schedule(self):
        x, y = trial()
        amp = amplitude(x, y)
        plus, _ = op.build(x, y, CELLS, .16, amp)
        minus, _ = op.build(x, y, CELLS, -.16, amp)
        big, _ = op.build(x, y, CELLS, 3., amp)
        for arm in plus:
            self.assertTrue(torch.equal(plus[arm], minus[arm]))
            self.assertEqual(torch.equal(plus[arm], big[arm]), arm in "fd")
        self.assertTrue(torch.equal(plus["h"], plus["f"]) and torch.equal(plus["b"], plus["d"]))
        self.assertTrue(torch.equal(big["h"], torch.lerp(x.double(), y.double(), math.exp(-1.5)).bfloat16()))

    def test_zero_replay_and_tiny_changes(self):
        x, y = trial()
        y[0, 0] = -0.
        out, w = op.build(x, y, CELLS, 0., amplitude(x, y))
        for arm in "hb":
            self.assertEqual(w["dose"][arm], w["dose"]["r"])
            self.assertEqual(tensor_digest(out[arm]), tensor_digest(y))
        x, y = x.abs()+1, y.abs()+1
        out, w = op.build(x, y, CELLS, 1.e-10, amplitude(x, y))
        for arm in "hb":
            self.assertEqual(w["dose"][arm]["dose2"], 0.)
            self.assertEqual(w["dose"][arm]["changed_rows"], 0)
            self.assertGreater(w["dose"][arm]["l2_error_max"], 0)
            self.assertTrue(torch.equal(out[arm], y))

    def test_strong_contraction_large_endpoint(self):
        x, y = trial()
        y *= 1.e10
        out, w = op.build(x, y, CELLS, 300., amplitude(x, y))
        self.assertTrue(torch.equal(out["h"], x))
        self.assertFalse(torch.equal(out["b"], x))
        self.assertLess(w["dose"]["b"]["pre_error_max"], 1.e-12)

    def test_exact_radial_and_identical_rows(self):
        x, y = trial()
        y[0] = x[0]
        y[1] = -2*x[1]
        y[2] = .5*x[2]
        y[3, :] = 0
        y[3, 0] = 1.
        x[3] = y[3]
        x[3, 1] = 2.**-70  # Tiny, but nonzero, tangent.
        out, w = op.build(x, y, CELLS, -.37, amplitude(x, y))
        self.assertEqual(w["radial_rows"], 3)
        self.assertTrue(torch.equal(out["h"][:3], out["b"][:3]))
        self.assertEqual(out["b"][3, 1], 0.)
        self.assertGreater(out["b"][3, 1793], 0.)
        for z in out.values():
            self.assertTrue(torch.equal(z[0], y[0]))
        y[0, 0] = -0.
        out, w = op.build(y, y, CELLS, .51, 0.)
        self.assertEqual(w["radial_rows"], len(CELLS))
        for arm, z in out.items():
            self.assertEqual(tensor_digest(z), tensor_digest(y))
            self.assertEqual(w["dose"][arm]["A"], 0.)
            self.assertEqual(w["dose"][arm]["dose2"], 0.)

    def test_reject_degenerate_roll_and_undefined_norm(self):
        y = torch.zeros(len(CELLS), 3584, dtype=torch.bfloat16)
        y[:, 0] = 1.
        for j in (0, 1):
            x = y.clone()
            x[:, 1792+j] = 1.
            if j:
                x[:, 1] = 1.
            with self.assertRaisesRegex(ValueError, "degenerate rolled tangent"):
                op.build(x, y, CELLS, .1, amplitude(x, y))
        # Midpoint of antipodes has no well-defined angle.
        with self.assertRaises(ValueError):
            op.build(-y, y, CELLS, 2*math.log(2), amplitude(-y, y))

    def test_input_guards_and_v2_precision(self):
        x, y = trial()
        amp = amplitude(x, y)
        self.assertNotEqual(amp, float((x.double()-y.double()).abs().mean()))
        for cells in (CELLS[::-1], CELLS[:-1]+[576], [False]+CELLS[1:],
                      CELLS[:-1]+[CELLS[-2]], cells_for({0}), sorted(CELLS[1:]+[5])):
            with self.assertRaises(ValueError):
                op.build(x, y, cells, .2, amp)
        for a, r in ((x, y.float()), (x[:-1], y), (x[:, :-1], y[:, :-1]), (x*0, y), (x, y*0)):
            with self.assertRaises(ValueError):
                op.build(a, r, CELLS, .2, amp)
        with self.assertRaisesRegex(ValueError, "invalid x/y norm"):
            op.build(x, y*0, CELLS, .2, amplitude(x, y*0))
        for delta, scale in ((False, amp), (math.nan, amp), (.2, math.inf), (.2, math.nextafter(amp, 1.))):
            with self.assertRaises(ValueError):
                op.build(x, y, CELLS, delta, scale)

    def test_reject_corrupted_and_resealed_witness(self):
        x, y = trial()
        amp, delta = amplitude(x, y), .2
        _, w = op.build(x, y, CELLS, delta, amp)
        hashes = tensor_digest(x), tensor_digest(y)
        for args in ((CELLS, *hashes[::-1], delta, amp), (CELLS, *hashes, -delta, amp),
                     (cells_for({0, 33}), *hashes, delta, amp), (CELLS, *hashes, delta, amp/2)):
            with self.assertRaises(ValueError):
                op.validate(w, *args)
        bad = copy.deepcopy(w)
        bad["dose"]["b"]["sha"] = "1"*64
        with self.assertRaisesRegex(ValueError, "checksum"):
            op.validate(bad, CELLS, *hashes, delta, amp)
        for path, value in [(("columns",), 256), (("projection_error_max",), .001),
                            (("dose", "x", "A"), amp), (("dose", "r", "A"), amp+.01),
                            (("dose", "b", "A"), amp*2), (("dose", "f", "A"), amp),
                            (("dose", "h", "lambda"), .95), (("dose", "h", "dose2"), 0.),
                            (("dose", "d", "changed_rows"), True), (("dose", "f", "pre_error_max"), .01),
                            (("dose", "b", "norm_error_max"), .5), (("dose", "d", "angle_mean"), .6)]:
            with self.subTest(path=path):
                bad = copy.deepcopy(w)
                cur = bad
                for key in path[:-1]:
                    cur = cur[key]
                cur[path[-1]] = value
                del bad["checksum"]
                bad["checksum"] = op._checksum(bad)
                with self.assertRaises(ValueError):
                    op.validate(bad, CELLS, *hashes, delta, amp)

    def test_maximum_extent(self):
        cells = cells_for(set(range(36))-{0, 27})
        x, y = trial(cells)
        amp = amplitude(x, y)
        with torch.inference_mode():
            outputs, w = op.build(x, y, cells, -.61, amp)
        doses = op.validate(w, cells, tensor_digest(x), tensor_digest(y), -.61, amp)
        self.assertLess(len(json.dumps(w)), 5000)
        self.assertEqual(doses["b"]["sha"], tensor_digest(outputs["b"]))


if __name__ == "__main__":
    unittest.main()
