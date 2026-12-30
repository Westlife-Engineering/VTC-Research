"""CPU invariants for graft relay and fixed-window interventions."""
import unittest
from types import SimpleNamespace

import torch

from e002.inc_paths import BANDS, TRAJECTORIES, design, window
from e002.inc_paths_check import decompose
from e002.inc_relay import layer_io


class AddPrefix(torch.nn.Module):
    def forward(self, x):
        return x.cumsum(dim=1)


class TestPaths(unittest.TestCase):
    def test_design_and_contrasts(self):
        settings = list(design())
        self.assertEqual(len(set(s[0] for s in settings)), 32)
        for receiver in ("N", "V"):
            full = [t for _, r, t, band in settings if r == receiver and band == (1, 28)]
            self.assertCountEqual(full, TRAJECTORIES)
        out = decompose([0, 2, 6, 10])
        self.assertEqual((out["local"], out["outside"], out["interaction"]), (3, 7, 2))
        self.assertEqual(out["total"], out["local"]+out["outside"])

    def test_partition(self):
        own, donor = list(range(28)), list(range(100, 128))
        windows = [window(own, donor, band) for band in BANDS]
        self.assertEqual([sum(x[i] == donor[i] for x in windows) for i in range(28)], [1]*28)
        self.assertEqual(window(own, donor, (1, 28)), donor)
        with self.assertRaises(ValueError):
            window(own, donor, (0, 7))
        with self.assertRaises(ValueError):
            window(own, donor[:-1], (1, 7))

    def test_restore_is_distinct_from_donor_switch(self):
        lm = SimpleNamespace(text=SimpleNamespace(layers=[AddPrefix() for _ in range(28)]))
        def run(raw, target=None):
            p = SimpleNamespace(embeds=torch.tensor([float(raw), 0., 0.]).reshape(1, 3, 1))
            with layer_io(lm, p, torch.tensor([1]), target) as hook:
                x = p.embeds
                for layer in lm.text.layers:
                    x = layer(x)
            return hook
        n, v = run(0), run(1)
        for lo, hi in BANDS:
            mix = window(n["trace"], v["trace"], (lo, hi))
            replay = run(0, mix)
            self.assertEqual([int(x.item()) for x in replay["trace"]],
                             [i-1 if lo <= i <= hi else 0 for i in range(1, 29)])
            if hi < 28:
                self.assertEqual(replay["changed"][hi], 1)
                self.assertEqual(replay["trace"][hi].item(), 0.)
                self.assertFalse(any(replay["changed"][hi+1:]))


if __name__ == "__main__":
    unittest.main()
