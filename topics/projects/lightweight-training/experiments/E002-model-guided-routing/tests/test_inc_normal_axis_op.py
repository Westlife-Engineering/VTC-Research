"""C3. Standalone synthetic BF16 CPU tests, no model or image data."""
import copy
import json
import math
import unittest

import torch

from e002 import inc_normal_axis_op as op
from e002.runlog import tensor_digest


def window(i):
    return i // 96 * 6 + i % 24 // 4


WINDOWS = [0, 2, 4, 6, 12, 13, 14, 19, 22, 23, 30, 35]
CELLS = [i for i in range(576) if window(i) in WINDOWS]


def random_inputs(cells):
    g = torch.Generator().manual_seed(42)

    def endpoints():
        x = torch.randn(len(cells), 3584, generator=g).bfloat16()
        y = (x.float() + .06 * torch.randn(x.shape, generator=g)).bfloat16()
        return x, y

    return *endpoints(), {k: endpoints() for k in "aow"}


def norm(x):
    return torch.linalg.vector_norm(x, dim=1, keepdim=True)


def unit(x):
    return x / norm(x)


def dot(x, y):
    return (x * y).sum(1, True)


def reject(x, e):
    return x - dot(x, e) * e


class TestNormalAxis(unittest.TestCase):
    def test_independent_reconstruction(self):
        x, y, donors = random_inputs(CELLS)
        x[1, 0] = -0.
        y[0, :3] = torch.tensor([-0., 2.**-80, 0.])
        hashes = tensor_digest(x), tensor_digest(y)
        before = {k: dict(x=tensor_digest(p), y=tensor_digest(q)) for k, (p, q) in donors.items()}
        out, witness = op.build(x, y, CELLS, donors)
        self.assertEqual(set(out), {a + sign for a in "aowfb" for sign in "pm"})
        self.assertEqual((tensor_digest(x), tensor_digest(y)), hashes)
        self.assertEqual(before, witness["donors"])
        dose = op.validate(json.loads(json.dumps(witness, allow_nan=False)), CELLS, *hashes)
        self.assertEqual(set(dose), set(out))
        self.assertEqual(witness["replay"], dict(x=hashes[0], y=hashes[1], direction=hashes[1]))
        # Verify remote-window origins in physical raster coordinates, with gaps.
        sources = {k: q.double() - p.double() for k, (p, q) in donors.items()}
        remote = dict(zip(WINDOWS, WINDOWS[6:] + WINDOWS[:6]))
        indices = []
        for i in CELLS:
            row, col = divmod(i, 24)
            u, v = divmod(remote[window(i)], 6)
            indices.append(CELLS.index((4 * u + row % 4) * 24 + 4 * v + col % 4))
        sources["f"] = sources["a"][indices]
        sources["b"] = torch.cat(sources["a"].chunk(2, 1)[::-1], 1)
        self.assertEqual(witness["delta_sha"], {k: tensor_digest(d) for k, d in sources.items()})
        a, r = x.double(), y.double()
        e = unit(a)
        tangent = reject(r, e)
        t = unit(tangent)
        for arm, z in out.items():
            with self.subTest(arm=arm):
                d = dose[arm]
                self.assertEqual(z.dtype, torch.bfloat16)
                self.assertEqual(d["sha"], tensor_digest(z))
                self.assertEqual(d["effective_rows"], len(CELLS))
                self.assertEqual(d["eligible_fraction"], 1.)
                raw = sources[arm[0]]
                plane = reject(raw, e)
                h = reject(plane, t)
                sign = 1 if arm.endswith("p") else -1
                reference = dot(r, e) * e + math.sqrt(.75) * tangent + sign * .5 * norm(tangent) * unit(h)
                self.assertTrue(torch.equal(z, reference.bfloat16()))
                actual = z.double()
                rotated = unit(reject(actual, e))
                turn = dot(rotated, t).acos()
                delta = dot(rotated, unit(plane)) - dot(t, unit(plane))
                metrics = dict(natural_cos_mean=dot(t, unit(plane)).mean(),
                               residual_ratio_mean=(norm(h) / norm(raw)).mean(),
                               cos_delta_mean=delta.mean(), turn_mean=turn.mean(),
                               turn_error_max=(turn - math.pi / 6).abs().max(),
                               l2_mean=norm(actual - r).mean(), target_l2_mean=norm(reference - r).mean(),
                               x_l2_mean=norm(actual - a).mean(), target_x_l2_mean=norm(reference - a).mean(),
                               angle_error_max=(dot(unit(actual), e).acos() - dot(unit(r), e).acos()).abs().max(),
                               norm_error_max=(norm(actual) / norm(r) - 1).abs().max())
                for k, v in metrics.items():
                    self.assertAlmostEqual(d[k], float(v), places=10, msg=k)

    def test_shared_fallback_and_wrong_way_turn(self):
        x = torch.zeros(len(CELLS), 3584, dtype=torch.bfloat16)
        x[:, 0] = 1
        y = x.clone()
        y[:, 1] = 1
        y[0] = x[0]
        y[1, 1] = 1.e-6
        y[2] = 0
        x[3] = 0
        donors = {k: (torch.zeros_like(x), x.roll(2, 1)) for k in "aow"}
        # Restore the row whose x was zero. Trigger a different failure per row.
        for _, q in donors.values():
            q[3, 2] = 1.
        donors["w"][1][4] = 0
        donors["o"][1][5, 1] = 21.  # residual ratio below .05
        donors["o"][1][6, 1] = 19.  # eligible but +30 deg overshoots
        donors["a"][1][7] = x[7].roll(1792)  # b projected away
        donors["a"][1][8] = x[8]            # a projected away
        out, trace = op.build(x, y, CELLS, donors)
        for k, z in out.items():
            d = trace["dose"][k]
            self.assertEqual(d["eligible_rows"], len(CELLS) - 9)
            self.assertTrue(torch.equal(z[:6], y[:6]))
            self.assertTrue(torch.equal(z[7:9], y[7:9]))
            # f carries the radial source at row 8 to the other half.
            row = CELLS.index(96 * (WINDOWS[8] // 6) + 4 * (WINDOWS[8] % 6))
            self.assertTrue(torch.equal(z[row], y[row]))
            self.assertEqual(d["changed_rows"], d["eligible_rows"])
            self.assertEqual(d["effective_rows"], d["eligible_rows"] - int(k == "op"))
        out, trace = op.build(x, x, CELLS, donors)
        self.assertTrue(all(d["eligible_rows"] == 0 for d in trace["dose"].values()))
        self.assertTrue(all(tensor_digest(z) == tensor_digest(x) for z in out.values()))

    def test_zero_realized_dose_allowed(self):
        # The source tangent exists, but all changed coordinates round back.
        x = torch.ones(len(CELLS), 3584, dtype=torch.bfloat16)
        y = x.clone()
        y[:, 0] += .0078125
        d = x.clone()
        d[:, ::2] = -1
        out, trace = op.build(x, y, CELLS, {k: (torch.zeros_like(x), d) for k in "aow"})
        for k, z in out.items():
            dose = trace["dose"][k]
            self.assertEqual(dose["eligible_fraction"], 1.)
            self.assertGreater(dose["target_l2_mean"], 0.)
            self.assertEqual(dose["effective_rows"], 0)
            self.assertTrue(torch.equal(z, y))

    def test_full_extent_and_row_recheck(self):
        cells = [i for i in range(576) if window(i) not in (0, 24)]
        x, y, donors = random_inputs(cells)
        with torch.inference_mode():
            _, trace = op.build(x, y, cells, donors)
        rows = op.unpack_rows(trace, cells)
        self.assertEqual(len(rows["eligible"]), 544)
        self.assertAlmostEqual(float(rows["fp_cos_delta"].mean()),
                               trace["dose"]["fp"]["cos_delta_mean"], places=6)
        self.assertTrue((rows["am_cos_delta"] < 0).all())
        self.assertTrue((rows["ap_cos_delta"] > 0).all())
        trace["dose"]["ap"]["cos_delta_mean"] *= -1
        del trace["checksum"]
        trace["checksum"] = op._checksum(trace)
        with self.assertRaisesRegex(ValueError, "row summaries"):
            op.validate(trace, cells, tensor_digest(x), tensor_digest(y))
        trace["rows"] = trace["rows"][:-4]
        with self.assertRaisesRegex(ValueError, "row"):
            op.unpack_rows(trace, cells)

    def test_reject_bad_inputs_and_witness(self):
        x, y, donors = random_inputs(CELLS)
        for cells in (CELLS[::-1], CELLS[1:], [False] + CELLS[1:], sorted(CELLS[1:] + [4])):
            with self.assertRaises(ValueError):
                op.build(x, y, cells, donors)
        for bad in ({}, dict(donors, w=(x,)), dict(donors, o=(x.float(), y)),
                    dict(donors, a=(x, y[:, 1:])), dict(donors, a=(x, y * float("inf")))):
            with self.assertRaises(ValueError):
                op.build(x, y, CELLS, bad)
        _, trace = op.build(x, y, CELLS, donors)
        hashes = tensor_digest(x), tensor_digest(y)
        with self.assertRaises(ValueError):
            op.validate(trace, CELLS, *hashes[::-1])
        for path, value in [(("replay", "direction"), hashes[0]), (("permutation_sha", "b"), hashes[0]),
                            (("delta_sha", "f"), None), (("donors", "o", "x"), ""),
                            (("dose", "am", "sign"), 1), (("dose", "ap", "axis"), "w"),
                            (("dose", "bp", "norm_error_max"), .01),
                            (("dose", "wp", "eligible_rows"), 0),
                            (("dose", "om", "target_l2_mean"), 0.)]:
            bad = copy.deepcopy(trace)
            obj = bad
            for k in path[:-1]:
                obj = obj[k]
            obj[path[-1]] = value
            del bad["checksum"]
            bad["checksum"] = op._checksum(bad)
            with self.assertRaises(ValueError, msg=path):
                op.validate(bad, CELLS, *hashes)
        trace["donors"]["w"]["x"] = hashes[0]
        with self.assertRaisesRegex(ValueError, "checksum"):
            op.validate(trace, CELLS, *hashes)


if __name__ == "__main__":
    unittest.main()
