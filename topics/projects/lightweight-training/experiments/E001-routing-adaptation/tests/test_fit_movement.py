"""Synthetic CPU checks for A6b replay statistics."""
import unittest
import numpy as np
import torch

from lt.fit_movement import describe, energy, paired, per_image, rebuild, summarize, tensor_hash


class Movement(unittest.TestCase):
    def test_three_components(self):
        # Shared 2, image +/-1, row +/-3. All three terms are nonzero.
        d = torch.tensor([[[4.], [-2.]], [[6.], [0.]]])
        base = np.ones(2)
        stats = per_image(d, base)
        row = summarize(stats, base, np.arange(2))
        self.assertEqual((row["shared"], row["between"], row["within"]), (4., 1., 9.))
        self.assertEqual(row["energy"], 14.)
        self.assertEqual(row["token_change"], .75)
        self.assertAlmostEqual(row["relative"], np.sqrt(14))
        # Group means must be recomputed for each route independently.
        one = summarize(stats, base, np.array([0]))
        self.assertEqual((one["shared"], one["between"], one["within"]), (1., 0., 9.))

    def test_rounding_and_adjacent(self):
        x = torch.ones((1, 2, 2), dtype=torch.bfloat16)
        groups = {"all": np.arange(1)}
        origin = x.float(), x
        tiny = x.float()+.0001
        before = tiny, tiny.bfloat16()
        rows = []
        describe(("m", "warm", 0), origin, origin, None, energy(x), groups, rows, [])
        self.assertIsNone(rows[1]["shared_fraction"])
        self.assertEqual(rows[1]["energy"], 0)
        rows = []
        now = tiny.clone()
        now[0, 0, 0] = 1.5
        describe(("m", "warm", 24), origin, (now, now.bfloat16()), before,
                 energy(x), groups, rows, [])
        self.assertEqual(rows[0]["scalar_change"], 1)
        self.assertEqual((rows[1]["scalar_change"], rows[1]["token_change"]), (.25, .5))
        self.assertGreater(rows[1]["rounding_energy"], 0)
        self.assertNotEqual(rows[0]["energy"], rows[2]["energy"])
        self.assertEqual(rows[1]["energy"], rows[3]["energy"])

    def test_cached_sources(self):
        z = torch.arange(8, dtype=torch.bfloat16).view(4, 2)
        expected = torch.tensor([[2., 3.], [4., 5.]], dtype=torch.bfloat16)
        pool = dict(meta=dict(name="pool"), sources=[[0, 2], [1, 3]],
                    feature_sha256=tensor_hash(expected))
        self.assertTrue(torch.equal(rebuild(z, pool), expected))
        slot = dict(meta=dict(name="div"), idx=[1, 2], feature_sha256=tensor_hash(expected))
        self.assertTrue(torch.equal(rebuild(z, slot), expected))
        slot["idx"].reverse()
        with self.assertRaisesRegex(ValueError, "input SHA"):
            rebuild(z, slot)

    def test_counterexample(self):
        a, b = np.array([.5, .2, .1, .4]), np.array([.1, .3, .1, .5])
        idx = np.array([2, 1, 0])
        p = paired(a, b, idx)
        self.assertEqual((p["up"], p["equal"], p["down"]), (1, 1, 1))
        self.assertEqual(p["opposite_index"], 1)
        self.assertEqual(paired(b, a, idx)["opposite_index"], 1)
        self.assertIsNone(paired(a, a, idx)["opposite_index"])


if __name__ == "__main__":
    unittest.main()
