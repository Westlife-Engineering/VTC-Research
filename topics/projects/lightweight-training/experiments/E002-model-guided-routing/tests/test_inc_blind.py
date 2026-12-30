"""CPU-only, synthetic checks of the blind-coordinate controls."""
import copy
import unittest

import torch

from e002 import inc_blind as b, inc_blind_check as check
from e002.runlog import tensor_digest


class BlindTest(unittest.TestCase):
    def test_draw(self):
        def item(n):
            return dict(pair_id=n, group_id=n, camera="C1", product="A", image_sha256=str(n),
                        resized_sha256=str(10+n), role="irrelevant")
        t, a, c = item(1), item(2), item(3)
        wrong = [dict(item(4), **{k: t[k]}) for k in ("pair_id", "group_id", "image_sha256", "resized_sha256")]
        wrong.extend([dict(item(4), camera="C2"), dict(item(4), product="B")])
        with self.assertRaises(ValueError):
            b.assign(t, wrong)
        d, n, key = b.assign(t, [a, c]+wrong)
        self.assertEqual(n, 2)
        self.assertEqual((d, n, key), b.assign(dict(t, role="other"), [c, a]))
        self.assertNotIn("role", b.identity(d))

    def setUp(self):
        gen = torch.Generator().manual_seed(42)
        self.r = torch.randn(576, 16, generator=gen).bfloat16()
        self.donor = dict(cells=list(range(12, 36)), donor_sha="fixed")
        self.x = dict(dev=torch.ones(len(b.TAPS), 576), div=torch.arange(575, 503, -1),
                      blind=self.donor, support_z_sha=tensor_digest(self.r),
                      z=torch.randn(576, 16, generator=gen).bfloat16())

    def row(self, arm):
        r, ri, q, qi, sel = b.route(arm, self.x, self.r, "s")
        self.assertTrue(torch.equal(q, (self.r if arm.endswith(".refvalue") else self.x["z"])[qi]))
        self.assertTrue(torch.equal(ri, torch.arange(576).reshape(24,24)[::6,::6].flatten()))
        pos = check.positions(qi, 93)[1]
        self.assertEqual(pos.shape, (3,1,93))
        self.assertEqual(pos[0,0,-1], 100)
        sel.update(pos_sha256=tensor_digest(pos), row_hashes=list(map(tensor_digest, (r, ri, q, qi))))
        return dict(arm=arm, selection=sel, input=dict(rows_ref=16, rows_query=24, length=93,
                    text_tokens=53, query_index=(qi+593).tolist()))

    def test_all_modes(self):
        for a in b.ARMS:
            row = self.row(a)
            n = check.verify(row, self.x, self.donor)
            self.assertEqual(n, {"late24":24, "div24":0, "grid24":0, "blind24":12}[a.split(".")[0]])
            self.assertEqual(row["selection"]["changed_rows"], 24 if a.endswith(".refvalue") else 0)

    def test_tamper(self):
        good = self.row("blind24.pool.refvalue")
        for key, bad in [("blind", None), ("query_cells", list(range(24))), ("changed_rows", 0),
                         ("overlap_h24", 22), ("support_at_cells_sha", "0"*64), ("pos_sha256", "")]:
            row = copy.deepcopy(good)
            row["selection"][key] = bad
            with self.assertRaises(ValueError):
                check.verify(row, self.x, self.donor)
        self.x["blind"]["cells"][0] = 13
        with self.assertRaises(ValueError):
            b.route("blind24.pool", self.x, self.r, "s")

    def test_blind_invariant(self):
        before = self.row("blind24.pool")
        self.x["dev"][:, 200:224] += 1
        self.r = self.r.neg()
        self.x["support_z_sha"] = tensor_digest(self.r)
        after = self.row("blind24.pool")
        self.assertEqual(before["selection"]["row_hashes"][2:], after["selection"]["row_hashes"][2:])
        self.assertEqual(check.verify(after, self.x, self.donor), 0)
        self.assertNotEqual(before["selection"]["row_hashes"][0], after["selection"]["row_hashes"][0])


if __name__ == "__main__":
    unittest.main()
