"""Synthetic CPU checks of the Z4 window-cell partitions and error records."""
import hashlib
import json
import unittest
from unittest.mock import patch

import torch

from e002 import inc_pairgrid_groups as g


def random_rows(width, seed):
    return torch.randn(2304, width, generator=torch.Generator().manual_seed(seed)).bfloat16()


class PairGridGroups(unittest.TestCase):
    def test_first_choice_on_ties_and_enumeration_order(self):
        x = torch.tensor([[2, 2, 2, 2], [0, 0, 5, 5], [0, 5, 0, 5], [0, 5, 5, 0],
                          [0, 0, 0, 8], [0, 8, 0, 0]], dtype=torch.bfloat16).repeat(96, 1)
        for mode, expected in (("f", [0, 0, 0, 0, 3, 1]), ("w", [0, 0, 0, 0, 3, 1]),
                               ("p", [0, 0, 1, 2, 0, 0])):
            _, stats = g.choose(x.reshape(-1, 1), mode, 8)
            self.assertEqual(stats["choices"], expected * 96)
            self.assertEqual(stats["optimal_cells"], 576)

    def test_blind_is_big_endian_content_independent(self):
        x, y = random_rows(17, 9), random_rows(5, 12)
        for mode, mod in (("r", 4), ("q", 3)):
            for layer in (8, 16):
                expected = [int(hashlib.sha256(f"Z4-{layer}-{i}".encode()).hexdigest(), 16) % mod
                            for i in range(576)]
                for z in (x, y):
                    _, stats = g.choose(z, mode, layer)
                    self.assertEqual(stats["choices"], expected)

    def test_all_rows_independent_membership_and_restore(self):
        x, src = random_rows(1280, 12), random_rows(13, 7)
        ids = torch.arange(2304)
        for mode in ("f", "r", "p", "q", "w"):
            group, info = g.choose(x, mode, 16)
            check, empty = g.choose(x, mode, 16, audit=False)
            self.assertEqual(empty, {})
            summary = g.validate(json.loads(json.dumps(info, allow_nan=False)), mode, 16)
            pairs = mode in ("p", "q")
            self.assertEqual(sum(summary[f"slot{i}"] for i in range(4)), 1152 if pairs else 576)
            self.assertEqual(sum(summary[f"choice{i}"] for i in range(4)), 576)
            rows, labels, first = [], [], []
            for i, k in enumerate(info["choices"]):
                selected = {0, k + 1} if pairs else {k}
                indices = [[4*i + s for s in range(4) if (s in selected) == keep]
                           for keep in (True, False)]
                rows.extend(src[idx].float().mean(0).bfloat16() for idx in indices)
                first.extend(min(idx) for idx in indices)
                labels.extend(2*i + int(s not in selected) for s in range(4))
            avg = torch.stack(rows)
            self.assertTrue(torch.equal(group.reduce(src), avg))
            self.assertTrue(torch.equal(check.reduce(src), avg))
            self.assertEqual(group.pick(ids).tolist(), first)
            self.assertTrue(torch.equal(group.expand(avg), avg[labels]))
            y = random_rows(13, 19)[:1152]
            updated = (src.float() + (y.float() - avg.float())[labels]).bfloat16()
            self.assertTrue(torch.equal(group.restore(src, avg, y), updated))
            neg = -torch.zeros_like(src)
            self.assertTrue(torch.equal(group.restore(neg, y, y).view(torch.int16), neg.view(torch.int16)))

    def test_fp32_sums_and_independent_error(self):
        entry = torch.tensor([0, 0, 0, 9], dtype=torch.bfloat16).repeat(576).reshape(-1, 1)
        src = torch.tensor([1024, 1, -1024, 9], dtype=torch.bfloat16).repeat(576).reshape(-1, 1)
        group, _ = g.choose(entry, "f", 8)
        self.assertEqual(group.reduce(src)[:2].flatten().tolist(), [9., torch.tensor(1/3).bfloat16().item()])
        x = torch.tensor([0, 0, 1, 9], dtype=torch.bfloat16).repeat(576).reshape(-1, 1)
        _, info = g.choose(x, "f", 8)
        self.assertAlmostEqual(info["cell_sse"], 576 * (82 - 100/4))
        self.assertAlmostEqual(info["group_sse"], 576 * 2/3, delta=.001)
        q = 576 * 3 * (torch.tensor(1/3).bfloat16().item() - 1/3)**2
        self.assertAlmostEqual(info["quant_sse"], q, delta=1e-7)
        self.assertAlmostEqual(info["rounded_sse"], 576 * 2/3 + q, delta=.001)

    def test_audit_rejects_cross_cell_and_nonoptimal(self):
        x = random_rows(5, 8)
        original = g.Groups.expand
        with patch.object(g.Groups, "expand", lambda self, y: original(self, y).roll(4, 0)):
            with self.assertRaisesRegex(ValueError, "cross-cell"):
                g.choose(x, "f", 8)
        with patch.object(g, "_pair_error", lambda v: v.new_zeros(576, 3)):
            with self.assertRaisesRegex(ValueError, "nonoptimal"):
                g.choose(x, "p", 8)

    def test_bad_inputs_and_evidence(self):
        x = random_rows(7, 1)
        for args in ((x.float(), "f", 8), (x[:-1], "p", 8), (x, "a", 8), (x, "q", 7),
                     (x * float("nan"), "p", 8)):
            with self.assertRaises(ValueError):
                g.choose(*args)
        group, info = g.choose(x, "r", 8)
        ids = info["choices"][::-1]
        for changes in (dict(mode="f"), dict(slots=[0]*4), dict(checked_rows=2303),
                        dict(group_sse=-1), dict(rounded_sse=0), dict(quant_sse=float("inf")),
                        dict(choices=ids), dict(choices=ids, choices_sha256=hashlib.sha256(bytes(ids)).hexdigest())):
            with self.assertRaises(ValueError):
                g.validate(dict(info, **changes), "r", 8)
        with self.assertRaises(ValueError):
            group.restore(x, x, x)


if __name__ == "__main__":
    unittest.main()
