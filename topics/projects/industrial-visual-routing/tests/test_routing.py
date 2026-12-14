from __future__ import annotations
import os, sys, unittest, itertools, math, ast
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from shared.routing import *
from s2prune import allocation as upstream


class TestSelector(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.x = torch.randn(37, 42)
        self.im = Image.fromarray(
            np.random.default_rng(42).integers(0, 256, (225, 619), dtype=np.uint8)
        )

    def test_equivalent_reference_divprune(self):
        # Evaluate the two inspected, pure functions from the pinned author file.
        p = next((Path(os.environ["R"]) / "sources/vbdi").glob("**/llava_arch.py"))
        assert (
            hashlib.sha256(p.read_bytes()).hexdigest()
            == "6df2e3369d8d747ab3a8e74b0a829aaabb1ecf43fa2a5fb7eb801d15864b315c"
        )
        ns = {"torch": torch}
        functions = [
            n
            for n in ast.walk(ast.parse(p.read_text()))
            if isinstance(n, ast.FunctionDef) and n.name in ("pairwise_cosine_similarity", "DivPrune")
        ]
        self.assertEqual(len(functions), 2)
        for node in functions:
            exec(compile(ast.Module(body=[node], type_ignores=[]), str(p), "exec"), ns)
        obj = type("Reference", (), {f.name: ns[f.name] for f in functions})()
        order, d = obj.DivPrune(self.x, len(self.x), threshold_ratio=0.5)
        ours, _ = diversity(self.x, len(order), "V")
        self.assertTrue(torch.equal(ours, order))
        naive = []
        for _ in range(len(order)):
            score = [
                min(float(d[i, j]) for j in (naive if naive else range(len(self.x))) if j != i)
                if i not in naive
                else -math.inf
                for i in range(len(self.x))
            ]
            naive.append(int(np.argmax(score)))
        self.assertEqual(naive, ours.tolist())

    def test_dpp_determinant(self):
        x = self.x[:12]
        for trial in range(9):
            a = torch.randn(42)
            v = F.normalize(x)
            r = v @ F.normalize(a, dim=0)
            r = (r - r.min()) / (r.max() - r.min())
            kernel = r[:, None] * (v @ v.T) * r[None, :]
            expected = []
            for _ in range(7):
                cand = [
                    (float(torch.linalg.det(kernel[expected + [i]][:, expected + [i]].double())), i)
                    for i in range(12)
                    if i not in expected
                ]
                expected.append(max(cand)[1])
            ids, trace = diversity(x, 7, "Q", a)
            self.assertEqual(expected, ids.tolist())

    def test_degenerate(self):
        for value in (0.0, 1.0):
            x = torch.full((32, 32), value)
            for m in ["V", "Q", "N"]:
                ids, trace = diversity(x, 30, m, torch.ones(32))
                self.assertEqual(ids.tolist(), list(range(30)))
                self.assertTrue(torch.isfinite(trace["pivots"]).all())
        for m in ["V", "N", "Q"]:
            for k in (1, len(self.x)):
                ids, _ = diversity(self.x, k, m, self.x[0])
                self.assertEqual(k, ids.unique().numel())

    def test_erc(self):
        for k, g in [(192, 9), (128, 8), (128, 9), (64, 5)]:
            for img in [self.im, Image.new("L", (19, 990), 127)]:
                a = torch.randn(576)
                ref = upstream.select_s2prune_tokens(a, img, 24, 24, k, g)
                for m in ("A", "B", "C", "L", "G", "H", "R"):
                    ids, t = erc_route(a, img, "image", k, g, m)
                    self.assertEqual(ids.unique().numel(), k)
                    self.assertTrue(min(ids) >= 0 and max(ids) < 576)
                    if m in ("C", "L", "R"):
                        self.assertEqual(ref.region_budgets, t["region_budgets"])
                    if m == "C":
                        self.assertEqual(sorted(ids.tolist()), ref.selected_indices.tolist())
                    if m == "B":
                        self.assertLessEqual(np.ptp(t["region_budgets"]), 1)
        self.assertEqual(len(set(UNIFORM)), 192)

    def test_dct(self):
        for h, w in ((17, 19), (18, 18), (1, 1)):
            x = np.random.default_rng(h).random((h, w))
            yr, ac = power_ratios(x)
            self.assertAlmostEqual(ac, float(x.var() / np.square(x).mean()), places=11)
            self.assertTrue(0.0 <= yr <= 1.0)
        self.assertEqual(power_ratios(np.zeros((4, 4))), (0.0, 0.0))
        z = torch.randn(6, 4, 4, 17)
        d = dct_matrix(4, z.device)
        c = torch.einsum("ij,bjkc,lk->bilc", d, z, d)
        self.assertTrue(torch.allclose(c[:, 0, 0], z.mean((1, 2)) * 4, atol=1.0e-6))
        recon = lambda v: torch.einsum("ij,bilc,lk->bjkc", d, v, d)
        self.assertTrue(torch.allclose(recon(c), z, atol=1.0e-6))
        c[:, 2:] = 0
        c[:, :, 2:] = 0
        self.assertTrue(torch.allclose(recon(c)[:, ::2, ::2], block_values(z, "D"), atol=1.0e-6))
        a = torch.ones(576, 16, dtype=torch.bfloat16)
        for count in (4, 9):
            for sel in ("U", "L"):
                choices, _ = blocks(self.im, "key", count, sel)
                for kind in ("D", "P"):
                    ix, y, focus = encode_blocks(a, choices, kind)
                    self.assertEqual(len(ix.unique()), 144 + count * 12)
                    self.assertEqual(len(focus), 16 * count)
                    self.assertTrue(torch.equal(y, a[ix]))

    def test_swap(self):
        idx = torch.arange(192)
        for how in ("target", "random"):
            for cells_ in ([1], [0, 198, 212], list(range(500))):
                out, t = swap_target(
                    idx, {"split": "dev", "target": [cells_, [1] * len(cells_)]}, "img", how
                )
                self.assertEqual(len(set(out.tolist())), 192)
                self.assertLessEqual(t["eligible"], 8)
        with self.assertRaises(AssertionError):
            swap_target(idx, {"split": "test"}, "a", "target")


if __name__ == "__main__":
    unittest.main()
