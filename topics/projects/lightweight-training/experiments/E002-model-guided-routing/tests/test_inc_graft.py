"""CPU checks for graft cells, dose, signs and resumable keys. No model or data download."""
import tempfile
import unittest
from pathlib import Path

import torch

from e002.inc_graft import controls, design, transplant
from e002.inc_graft_audit import contrasts
from e002.records import Store


class GraftTests(unittest.TestCase):
    def test_delta(self):
        nn, vv = torch.zeros(4, 3), torch.ones(4, 3)
        vv[1] = 0
        empty, changed = transplant(nn, vv, [])
        self.assertTrue(torch.equal(nn, empty))
        self.assertEqual(changed, [])
        mixed, changed = transplant(nn, vv, [1, 3])
        self.assertTrue(torch.equal(mixed[[1, 3]], vv[[1, 3]]))
        self.assertTrue(torch.equal(mixed[[0, 2]], nn[[0, 2]]))
        self.assertEqual(changed, [3])
        full, changed = transplant(nn, vv, list(range(4)))
        self.assertTrue(torch.equal(vv, full))
        self.assertEqual(changed, [0, 2, 3])
        self.assertEqual(nn.sum(), 0)
        for bad in ([1, 1], [-1], [4], [3, 2]):
            with self.assertRaises(ValueError):
                transplant(nn, vv, bad)

    def test_controls(self):
        rnd = torch.Generator().manual_seed(4)
        data = {s: dict(z=torch.rand((576, 8), generator=rnd), taps=[16],
                        dev=torch.rand((1, 576), generator=rnd), match_cell=torch.arange(576)[None])
                for s in ("N", "V")}
        target = {0, 23, 200, 323, 575}
        coverage = [1 if c in target else 0 for c in range(576)]
        regions, residual = controls("example", coverage, data)
        self.assertEqual((regions, residual), controls("example", coverage, data))
        self.assertEqual(regions["mask"], sorted(target))
        for name in ("random", "matched"):
            self.assertFalse(set(regions[name]) & target)
            self.assertEqual(len(set(regions[name])), len(target))
        self.assertEqual(regions["matched"], sorted(residual["assignment"]))
        self.assertEqual(residual["mae"]["dx"], 0)
        self.assertEqual(residual["mae"]["dy"], 0)
        for bad in ([0] * 576, [1] * 576, [1, 0]):
            with self.assertRaises(ValueError):
                controls("example", bad, data)

    def test_contrasts(self):
        effects = contrasts(dict(NN=-3., VN=1., NV=0., VV=7.))
        self.assertEqual(effects["insert"], 4)
        self.assertEqual(effects["remove"], 7)
        self.assertEqual(effects["interaction"], 3)
        self.assertEqual(effects["D"], effects["local"] + effects["outside"])
        self.assertEqual(effects["C"], 2)

    def test_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "graft.jsonl"
            store = Store(path)
            for model, expected in (("ad", 16), ("qwen", 8)):
                keys = list(design(model, "example"))
                self.assertEqual(len(set(keys)), expected)
                for key in keys:
                    store.put(key, {"test": "graft"})
                resumed = Store(path)
                for key in keys:
                    self.assertTrue(resumed.has(*key))
                with self.assertRaises(ValueError):
                    resumed.put(keys[0], {"test": "graft"})
            self.assertEqual(len(list(Store(path).all())), 24)


if __name__ == "__main__":
    unittest.main()
