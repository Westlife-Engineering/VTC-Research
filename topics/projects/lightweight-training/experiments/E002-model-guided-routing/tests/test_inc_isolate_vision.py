"""CPU tests with full physical lattice, reduced channels and a separate masked oracle."""
import copy
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from e002 import inc_isolate_vision as iso
from e002.runlog import tensor_digest


def window(c):
    return (c // 96)*6 + (c % 24)//4


ORDER = torch.tensor(sorted(range(576), key=window))
T, P = [1, 2, 7], [22, 23, 28]


def image(offset):
    a = torch.arange(2304).float()
    rows = torch.stack((a/2304 + offset, a.remainder(11)/10 + 1), dim=1)
    return torch.nn.functional.pad(rows.bfloat16(), (0, 1174)), torch.tensor([[1, 48, 48]])


def mix(x, pos, number):
    # Every row carries position-dependent content, summed in FP64 to be insensitive
    # to the permutation within each segment. A segmented calculation is still necessary.
    scale = .02 if number % 8 else .8
    return (x.double() + scale*(x.double() + pos.double()).mean(0) + .01*pos).bfloat16()


class Tower:
    spatial_merge_unit = 4
    fullatt_block_indexes = [7, 15, 23, 31]
    dtype = torch.bfloat16
    leak = False
    comparisons = 0

    def __init__(self):
        self.blocks = [self.block(i) for i in range(1, 33)]

    def patch_embed(self, pixels):
        return pixels[:, :2]

    def rot_pos_emb(self, grid):
        return (torch.arange(2304).float()[:, None]/131).repeat(len(grid), 1)

    def get_window_index(self, grid):
        return torch.cat([ORDER+576*j for j in range(len(grid))]), list(range(0, 2304*len(grid)+1, 64))

    def block(self, number):
        def call(x, cu_seqlens, position_embeddings):
            assert len(x) in (2304, 4608)
            assert cu_seqlens.dtype == torch.int32
            cos, sin = position_embeddings
            assert len(cos) == len(sin) == len(x)
            pos = cos - .5*sin
            cuts = cu_seqlens.tolist()
            if number % 8:
                assert cuts == list(range(0, len(x)+1, 64))
            elif self.leak and number == 8:
                cuts = [0, len(x)]
            return torch.cat([mix(x[i:j], pos[i:j], number) for i, j in zip(cuts, cuts[1:])])
        return call

    def compare_visual_encoder(self, images):
        assert len(images) == 2
        self.comparisons += 1
        return torch.stack([im[:100].repeat(1, 2) for im in images])

    def merger(self, x):
        return x.reshape(-1, 4, 2)[:, :, 0].contiguous()


class Host:
    inverse = ORDER.argsort()

    def __init__(self):
        self.vi = Tower()

    def grid(self, n):
        return torch.tensor([[1, 48, 48]]*n)

    def oracle(self, pixels, forbidden):
        # Remain in raster order, selecting by set membership on the raster.
        x = pixels[:, :2]
        theta = self.vi.rot_pos_emb(self.grid(1))
        pos = theta.cos() - .5*theta.sin()
        wins = torch.tensor([window(c) for c in range(576)]).repeat_interleave(4)
        group = torch.tensor([i in forbidden for i in wins.tolist()])
        windows = [(wins == k).nonzero().flatten() for k in range(36)]
        parts = [~group, group] if forbidden else [~group]
        features = {}
        for i in range(1, 33):
            y = torch.empty_like(x)
            for region in (parts if i % 8 == 0 else windows):
                y[region] = mix(x[region], pos[region], i)
            x = y
            if i in (7, 16, 24):
                features[f"h{i}"] = x.reshape(576, 4, 2)
        features.update(z=self.vi.merger(x), pre=x.reshape(576, 4, 2)[ORDER].reshape(2304, 2))
        return features

    def features(self, pixels, grid, taps):
        return self.oracle(pixels, [])

    def pair(self, ref, qry, taps):
        return dict(ref=self.oracle(ref, []), qry=self.oracle(qry, []))


class Isolate(unittest.TestCase):
    def setUp(self):
        self.host = Host()
        self.ref, self.qry = image(4), image(1)
        dims = patch.multiple(iso, HIDDEN=2, WIDTH=4)
        dims.start()
        self.addCleanup(dims.stop)

    def run_case(self, ad):
        counts = {}
        ref, arms, trace = iso.encode(self.host, self.ref if ad else None, self.qry, ad, T, P,
                                      ledger=SimpleNamespace(add=counts.update))
        self.assertEqual(tuple(arms), iso.ARMS)
        self.assertEqual(counts["replay_blocks"], 182)
        self.assertEqual(self.host.vi.comparisons, 7 if ad else 0)
        self.assertEqual(trace["ref_z"], tensor_digest(ref) if ad else None)
        if ad:
            self.assertTrue(torch.equal(ref, self.host.oracle(self.ref[0], [])["z"]))
        else:
            self.assertIsNone(ref)
        iso.check_trace(json.loads(json.dumps(trace, allow_nan=False)), ad, T, P)
        for tag, ids in [("t", T), ("p", P)]:
            oracle = self.host.oracle(self.qry[0], ids)
            for key in iso.TAPS:
                self.assertTrue(torch.equal(arms[tag][key], oracle[key]), (tag, key))
                self.assertTrue(torch.equal(arms["r"+tag][key], arms["a"][key]))
                self.assertGreater(trace["delta"][tag][key]["changed_cells"], 0)
                self.assertEqual(trace["delta"]["r"+tag][key]["changed_cells"], 0)
                self.assertEqual(trace["hashes"][tag][key], tensor_digest(oracle[key]))
            self.assertEqual(trace["zero"][tag]["changed_rows"], 3*64)
            self.assertEqual(trace["zero"][tag]["exact_outside"], 576-3*16)
        return trace

    def test_native(self):
        trace = self.run_case(False)
        self.assertEqual(trace["runs"]["p"]["boundaries"], [[0, 192, 2304]]*4)

    def test_ad_and_corruption(self):
        trace = self.run_case(True)
        self.assertEqual(trace["runs"]["t"]["boundaries"], [[0, 2304, 2496, 4608]]*4)
        for path, value in [
            (("runs", "zt", "boundaries", 3), [0, 2304, 4608]),
            (("runs", "rp", "lengths", 0), 2304),
            (("layouts", "p", "rows"), trace["layouts"]["t"]["rows"]),
            (("zero", "t", "changed_rows"), 191),
            (("delta", "t", "z", "bitmap"), "f"*144),
        ]:
            bad = node = copy.deepcopy(trace)
            for part in path[:-1]:
                node = node[part]
            node[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                iso.check_trace(bad, True, T, P)

    def test_detects_leak(self):
        self.host.vi.leak = True
        with self.assertRaisesRegex(ValueError, "leak from isolated window"):
            iso.encode(self.host, None, self.qry, False, T, P)

    def test_invalid_windows(self):
        for t, p in [([], []), ([0], [0]), ([1, 1], [2, 3]), ([0], [36]), ([0, 1], [2]),
                     (list(range(18)), list(range(18, 36)))]:
            with self.subTest(t=t, p=p), self.assertRaisesRegex(ValueError, "invalid forbidden"):
                iso.encode(self.host, None, self.qry, False, t, p)

    def test_exact_is_bitwise(self):
        with self.assertRaisesRegex(ValueError, "signed zero"):
            iso._exact(torch.tensor([0.]).bfloat16(), torch.tensor([-0.]).bfloat16(), "signed zero")


if __name__ == "__main__":
    unittest.main()
