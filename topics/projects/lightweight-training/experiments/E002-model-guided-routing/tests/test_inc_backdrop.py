"""Synthetic CPU tests for A6. No model, external data or GPU required."""
import copy
import unittest

import torch

from e002 import inc_backdrop as b, inc_backdrop_check as check
from e002.features import TAPS
from e002.runlog import tensor_digest


class BackdropTests(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(42)
        self.q, self.r = torch.randn(2, 576, 64, generator=rng).bfloat16()
        self.x = dict(z=self.q, dev=torch.randn(len(TAPS), 576, generator=rng))
        self.x["dev"][TAPS.index(24)] = 1  # tied, all kept in one band

    def row(self, arm):
        r, ri, q, qi, sel = b.route(arm, self.x, self.r, "")
        self.assertEqual(tuple(q.shape), (72, 64))
        self.assertTrue((qi.diff() > 0).all())
        pos = check.positions(qi, 141)[1]
        self.assertEqual(tuple(pos.shape), (3, 1, 141))
        self.assertEqual(pos[0, 0, -1], 100)
        sel.update(pos_sha256=tensor_digest(pos), template_sha256="0"*64,
                   row_hashes=list(map(tensor_digest, (r, ri, q, qi))))
        return dict(arm=arm, selection=sel, input=dict(rows_ref=16, rows_query=72, length=141,
                    text_tokens=53, query_index=(qi+593).tolist())), q, qi

    def test_geometry(self):
        expected = check.reconstruct(self.x)
        bg = {}
        for a in b.ARMS:
            row, q, qi = self.row(a)
            check.verify(row, expected)
            s = row["selection"]
            self.assertEqual(s["core"], list(range(24)))
            self.assertEqual(sorted(s["counts"]), [9]*8+[12]*40)
            self.assertEqual(sum(s["counts"]), 552)
            self.assertTrue(torch.equal(q[:24], self.q[:24]))
            bg[a] = q[24:]
        self.assertTrue(torch.equal(bg["bg.anchor"], self.q[qi[24:]]))
        self.assertTrue(torch.equal(bg["bg.roll"][19:], bg["bg.mean"][:-19]))
        self.assertTrue(torch.equal(bg["bg.roll"][:19], bg["bg.mean"][-19:]))
        self.assertFalse(torch.equal(bg["bg.mean"], bg["bg.anchor"]))
        self.assertLess(float((bg["bg.scale"].float().norm(dim=1)/bg["bg.anchor"].float().norm(dim=1)-1).abs().max()), .01)

    def test_raster_and_witness(self):
        self.x["dev"][TAPS.index(24), ::24] += 1
        for a in b.ARMS:
            row, q, qi = self.row(a)
            check.verify(row, check.reconstruct(self.x))
            self.assertTrue(torch.equal(q[qi % 24 == 0], self.q[::24]))
        for t, u in zip(b.route("q16.pool", self.x, self.r, ""), b.base.route("q16.pool", self.x, self.r, "")):
            if torch.is_tensor(t):
                self.assertTrue(torch.equal(t, u))
            else:
                self.assertEqual(t, u)

    def test_tampering(self):
        expected = check.reconstruct(self.x)
        row, _, _ = self.row("bg.mean")
        for key in ("anchors", "counts", "groups", "core", "bg_norms", "bg_sha", "pos_sha256", "roll"):
            bad = copy.deepcopy(row)
            bad["selection"][key] = None
            with self.assertRaises(ValueError):
                check.verify(bad, expected)
        row["selection"]["row_hashes"][2] = "0"*64
        with self.assertRaises(ValueError):
            check.verify(row, expected)
        for bad in ([2]*24, list(range(-1, 23)), list(range(23))):
            with self.assertRaises(ValueError):
                b.partition(bad)

    def test_mixed_uneven(self):
        rng = torch.Generator().manual_seed(8)
        for _ in range(4):
            x = dict(z=self.q, dev=torch.randn(len(TAPS), 576, generator=rng))
            expected = check.reconstruct(x)
            self.x = x
            for a in b.ARMS:
                check.verify(self.row(a)[0], expected)


if __name__ == "__main__":
    unittest.main()
