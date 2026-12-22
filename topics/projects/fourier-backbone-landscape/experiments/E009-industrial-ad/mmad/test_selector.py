"""CPU checks for the fixed-budget, one-image VisionSelector port."""

import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from selector import CELLS, GRID, INPUT_WIDTH, KEEP, PIXEL_SHAPE, REVISION, SHAPES, VisionSelector


class SelectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        working = tempfile.TemporaryDirectory(prefix="e009-selector-")
        cls.addClassCleanup(working.cleanup)
        cls.root = Path(working.name)
        rng = torch.Generator().manual_seed(42)
        cls.state = {name: torch.randn(shape, generator=rng, dtype=torch.bfloat16) * 0.06
                     for name, shape in SHAPES.items()}
        head = cls.root / "head.safetensors"
        save_file(cls.state, str(head), metadata={"revision": REVISION})
        cls.selector = VisionSelector(head, "cpu")
        cls.rows = torch.randn((CELLS, INPUT_WIDTH), generator=rng, dtype=torch.bfloat16)
        cls.pixels = torch.zeros(PIXEL_SHAPE, dtype=torch.bfloat16)
        cls.grid = torch.tensor([GRID])

    def test_bf16_official_math_and_topk(self):
        state = self.state
        rows = self.rows[None]
        q = torch.nn.functional.linear(rows, state["q_proj.weight"], state["q_proj.bias"])
        k = torch.nn.functional.linear(rows, state["k_proj.weight"], state["k_proj.bias"])
        expected = (torch.matmul(q, k.transpose(1, 2)) / 32).mean(-1)[0]
        self.assertTrue(torch.equal(self.selector.scores(self.rows), expected))
        selected = self.selector.select(self.pixels, self.grid, self.rows)
        self.assertEqual(selected.tolist(), sorted(expected.topk(KEEP).indices.tolist()))
        self.assertEqual(selected.unique().numel(), KEEP)

    def test_ties_use_published_torch_topk(self):
        rows = torch.zeros_like(self.rows)
        expected = torch.zeros(CELLS, dtype=torch.bfloat16).topk(KEEP).indices.sort().values
        self.assertTrue(torch.equal(self.selector.select(self.pixels, self.grid, rows), expected))

    def test_rejects_cross_image_and_wrong_width(self):
        for pixels,grid,rows in (
            (self.pixels.repeat(2, 1), self.grid.repeat(2, 1), self.rows.repeat(2, 1)),
            (self.pixels, self.grid, self.rows[:, :-1]),
            (self.pixels, torch.tensor([[1, 24, 96]]), self.rows),
        ):
            with self.assertRaises(ValueError):
                self.selector.select(pixels, grid, rows)

    def test_rejects_incompatible_head(self):
        path = self.root / "other.safetensors"
        save_file(self.state, str(path), metadata={"revision": "other"})
        with self.assertRaises(ValueError):
            VisionSelector(path, "cpu")
        wrong = dict(self.state, **{"q_proj.bias": self.state["q_proj.bias"][:-1]})
        save_file(wrong, str(path), metadata={"revision": REVISION})
        with self.assertRaises(ValueError):
            VisionSelector(path, "cpu")


if __name__ == "__main__":
    unittest.main()
