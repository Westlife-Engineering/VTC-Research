"""C1 synthetic CPU tests. No model, images or answer records required."""
import copy
import json
import unittest

import torch

from e002 import inc_recipient_op as op
from e002.runlog import tensor_digest


def window(i):
    r, c = divmod(i, 24)
    return (r // 4) * 6 + c // 4


def cells_for(windows):
    return [i for i in range(576) if window(i) in windows]


WINDOWS = [0, 1, 5, 7, 10, 11, 12, 14, 21, 26, 33, 35]
CELLS = cells_for(WINDOWS)


def trial(cells=CELLS, width=24):
    g = torch.Generator().manual_seed(42)
    x = torch.randn((len(cells), width), generator=g).bfloat16()
    y = (.82 * x.float() + .32 * torch.randn(x.shape, generator=g)).bfloat16()
    return x, y


def norm(x):
    return torch.linalg.vector_norm(x, dim=1, keepdim=True)


class TestRecipient(unittest.TestCase):
    def test_independent_donors_and_dose(self):
        x, y = trial()
        before = tensor_digest(x), tensor_digest(y)
        out, trace = op.build(x, y, CELLS)
        self.assertEqual(set(out), set("hvfbdn"))
        self.assertEqual((tensor_digest(x), tensor_digest(y)), before)
        trace = json.loads(json.dumps(trace, allow_nan=False))
        dose = op.validate(trace, CELLS, *before)
        self.assertEqual(set(dose), set("hvfbdnr"))
        self.assertEqual(trace["windows"], WINDOWS)
        self.assertEqual(trace["mean_donors"], len(CELLS) - 16)

        # Independent dense-map lookup, including gaps and noncontiguous
        # raster runs of the same 4x4 source window.
        a, r = x.double(), y.double()
        delta = r - a
        full = torch.full((24, 24, x.size(1)), float("nan"), dtype=torch.double)
        full.view(576, -1)[CELLS] = delta
        remote = dict(zip(WINDOWS, WINDOWS[6:] + WINDOWS[:6]))
        excluded = {k: delta[[window(i) != k for i in CELLS]].mean(0) for k in WINDOWS}
        self.assertEqual(tensor_digest(torch.stack(list(excluded.values())).float()), trace["mean_sha"])
        h, v, f = [], [], []
        for i in CELLS:
            row, col = divmod(i, 24)
            h.append(full[row, col + (-1 if col % 2 else 1)])
            v.append(full[row + (-1 if row % 2 else 1), col])
            u, w = divmod(remote[window(i)], 6)
            f.append(full[u * 4 + row % 4, w * 4 + col % 4])
        sources = dict(h=torch.stack(h), v=torch.stack(v), f=torch.stack(f),
                       b=torch.stack([excluded[window(i)] for i in CELLS]),
                       d=torch.cat(delta.chunk(2, 1)[::-1], 1))
        e = a / norm(a)
        center = (r * e).sum(1, keepdim=True) * e
        tangent = r - center
        target_angle = torch.atan2(norm(tangent), (r * e).sum(1, keepdim=True))
        for arm, z in dict(**out, r=y).items():
            with self.subTest(arm=arm):
                self.assertEqual(z.dtype, torch.bfloat16)
                self.assertEqual(dose[arm]["sha"], tensor_digest(z))
                if arm in sources:
                    d = sources[arm]
                    t = d - (d * e).sum(1, keepdim=True) * e
                    expected = center + norm(tangent) * t / norm(t)
                else:
                    expected = r if arm == "r" else norm(r) * e
                actual = z.double()
                self.assertLess(float((norm(expected - actual) / norm(r)).max()), .004)
                p = (actual * e).sum(1, keepdim=True)
                t = actual - p * e
                angle = torch.atan2(norm(t), p)
                target = 0. if arm == "n" else target_angle
                cosine = 0. if arm == "n" else ((t * tangent).sum(1, True) / norm(t) / norm(tangent)).mean()
                for key, val in dict(angle_mean=angle.mean(), angle_min=angle.min(), angle_max=angle.max(),
                                     angle_error_max=(angle - target).abs().max(), tangent_cos_mean=cosine,
                                     l2_mean=norm(actual - a).mean(), rel_l2_mean=(norm(actual - a) / norm(a)).mean(),
                                     norm_error_max=(norm(actual) / norm(r) - 1).abs().max(),
                                     changed_fraction=(actual != a).any(1).double().mean()).items():
                    self.assertAlmostEqual(dose[arm][key], float(val), places=5, msg=key)

    def test_maximum_extent_and_replay(self):
        cells = cells_for(set(range(36)) - {1, 18})
        x, y = trial(cells, 3584)
        y[0, :4] = torch.tensor([-0., 0., 2.**-70, -2.**-50])
        self.assertNotEqual(tensor_digest(y), tensor_digest((x.float() + (y.float() - x.float())).bfloat16()))
        with torch.inference_mode():
            out, trace = op.build(x, y, cells)
        self.assertEqual(trace["replay"], dict(add=tensor_digest(y), direction=tensor_digest(y)))
        self.assertEqual(trace["roll"], 1792)
        self.assertEqual(trace["columns"], 3584)
        self.assertEqual(tensor_digest(out["d"]), trace["dose"]["d"]["sha"])
        op.validate(trace, cells, tensor_digest(x), tensor_digest(y))

    def test_same_length_can_leave_norm_control_unchanged(self):
        x = torch.zeros(len(CELLS), 4, dtype=torch.bfloat16)
        x[:, 0] = 1
        y = x.roll(1, 1)
        out, trace = op.build(x, y, CELLS)
        self.assertTrue(torch.equal(out["n"], x))
        self.assertEqual(trace["dose"]["n"]["changed_fraction"], 0.)
        self.assertEqual(trace["dose"]["n"]["tangent_defined_fraction"], 0.)
        self.assertEqual(trace["dose"]["d"]["changed_fraction"], 1.)

    def test_small_final_norm_near_radial_direction(self):
        x, _ = trial(width=128)
        y = (x.float() * .02).bfloat16()
        y[:, 42] += .005
        _, trace = op.build(x, y, CELLS)
        self.assertEqual(trace["replay"]["direction"], tensor_digest(y))
        self.assertLess(trace["projection_error_max"], 1.e-5)

    def test_own_window_excluded_from_broadcast(self):
        x, y = trial()
        original, _ = op.build(x, y, CELLS)
        rows = [window(i) == 10 for i in CELLS]
        # Perturb one large donor, leaving another recipient of its own window unchanged.
        y[rows.index(True)] *= 1024.
        altered, _ = op.build(x, y, CELLS)
        self.assertTrue(torch.equal(original["b"][rows][1:], altered["b"][rows][1:]))
        self.assertFalse(torch.equal(original["b"][0], altered["b"][0]))

    def test_reject_bad_layout_and_input(self):
        x, y = trial()
        for cells in (CELLS[::-1], [False] + CELLS[1:], CELLS[1:] + [CELLS[-1]],
                      cells_for(WINDOWS + [32]), CELLS[1:] + [576], cells_for(WINDOWS[:-2]),
                      sorted(CELLS[1:] + [8]), cells_for(range(36))):
            with self.assertRaises(ValueError):
                op.build(x, y, cells)
        for a, r in ((x.float(), y), (x, y[:-1]), (x[:, :-1], y[:, :-1]),
                     (x * 0, y), (x, y * float("nan")), (x, x), (x, -2 * x)):
            with self.assertRaises(ValueError):
                op.build(a, r, CELLS)

    def test_reject_radial_and_cancelling_sources(self):
        x = torch.zeros(len(CELLS), 4, dtype=torch.bfloat16)
        x[:, 0] = 1
        y = x.clone()
        y[:, 2] = 1
        with self.assertRaisesRegex(ValueError, "radial source in d"):
            op.build(x, y, CELLS)
        y[::2, 2] = -1
        with self.assertRaisesRegex(ValueError, "source in b"):
            op.build(x, y, CELLS)
        x[0] = torch.tensor([0, 0, 1, 0])
        with self.assertRaisesRegex(ValueError, "radial source in h"):
            op.build(x, y, CELLS)

    def test_reject_trace_corruption_and_threshold(self):
        x, y = trial()
        _, trace = op.build(x, y, CELLS)
        hashes = tensor_digest(x), tensor_digest(y)
        with self.assertRaises(ValueError):
            op.validate(trace, CELLS, *hashes[::-1])
        with self.assertRaises(ValueError):
            op.validate(trace, cells_for(range(12)), *hashes)
        bad = copy.deepcopy(trace)
        bad["dose"]["h"]["sha"] = "1" * 64
        with self.assertRaisesRegex(ValueError, "checksum"):
            op.validate(bad, CELLS, *hashes)
        for path, value in [(("dose", "v", "norm_error_max"), .005),
                            (("dose", "f", "angle_error_max"), .005),
                            (("dose", "r", "sha"), "a" * 64),
                            (("dose", "b", "changed_rows"), 0),
                            (("dose", "n", "angle_error_max"), 0.),
                            (("permutation_sha", "h"), trace["permutation_sha"]["v"]),
                            (("replay", "add"), hashes[0]), (("mean_sha",), None)]:
            with self.subTest(path=path):
                bad = copy.deepcopy(trace)
                obj = bad
                for k in path[:-1]:
                    obj = obj[k]
                obj[path[-1]] = value
                del bad["checksum"]
                bad["checksum"] = op._checksum(bad)
                with self.assertRaises(ValueError):
                    op.validate(bad, CELLS, *hashes)


if __name__ == "__main__":
    unittest.main()
