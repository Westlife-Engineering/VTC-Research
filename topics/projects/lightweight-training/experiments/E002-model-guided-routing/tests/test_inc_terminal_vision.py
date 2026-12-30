"""M9 synthetic CPU tests. No model files, images or CUDA."""
import copy
import hashlib
import json
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch import nn
from torch.nn.functional import cosine_similarity

from e002 import inc_terminal_vision as v


CELLS = [0, 6, 22, 41, 68, 91, 170, 260, 368, 401, 532, 575]
ORDER = torch.tensor([24*(4*i+r)+4*j+c for i in range(6) for j in range(6)
                      for r in range(4) for c in range(4)])


class Last(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = nn.Identity()
        self.norm2 = nn.ReLU()
        self.mlp = nn.Identity()
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        y = x + self.attn(x.roll(7, 1))
        self.y = y
        return y + self.mlp(self.norm2(y).roll(10, 1))


class Merger(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []
        self.spoil_support = False

    def forward(self, x):
        self.calls.append(x.shape)
        if len(self.calls) == 1:
            self.start = x.clone()
        if len(x) == 4608:
            assert torch.equal(x[:2304], self.start[:2304])
        out = x.view(-1, 4, 1280)[:, :, :896].reshape(-1, 3584)
        if self.spoil_support and len(self.calls) > 2:
            out[0, 0] += 1
        return out


class Host:
    def __init__(self):
        self.inverse = ORDER.argsort()
        self.last, self.merge = Last().eval(), Merger().eval()
        self.vi = SimpleNamespace(blocks=[None]*31+[self.last], spatial_merge_unit=4, merger=self.merge)
        self.compares = 0

    def features(self, px, grid, taps):
        assert taps == (16, 24, 31, 32)
        x = px.index_select(0, ORDER).flatten(0, 1)
        raw = self.last(x)
        merged = self.merge(raw)
        return dict(h16=px, h24=px, h31=px, h32=raw.view(576, 4, 1280)[self.inverse],
                    z=merged[self.inverse])

    def pair(self, ref, query, taps):
        assert taps == (16, 24, 31, 32)
        self.compares += 1
        # Concatenate two images in original window order, preserving the pair boundary.
        rows = torch.cat([ref[ORDER], query[ORDER]]).flatten(0, 1)
        pre = self.last(rows)
        out = self.merge(pre)
        def one(i, px):
            raw = pre[2304*i:2304*(i+1)]
            return dict(h16=px, h24=px, h31=px, h32=raw.view(576, 4, 1280)[self.inverse],
                        pre=raw, z=out[576*i:576*(i+1)][self.inverse])
        return dict(ref=one(0, ref), qry=one(1, query), cmp_ref=out[:100], cmp_qry=out[-100:])


class TerminalTest(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(1120)
        self.ref, self.query = [torch.randn((576, 4, 1280), generator=g).bfloat16() for _ in range(2)]
        self.query[0] = 0  # explicitly exercise the zero-dose denominator

    def check_host(self, ad):
        host = Host()
        cached = None if ad else Host().features(self.ref, None, v.TAPS)
        ref, live, writes, distances, trace = v.encode(
            host, ad, (self.ref, None), (self.query, None), cached, CELLS)
        self.assertEqual((host.compares, host.last.calls), (int(ad), 1))
        self.assertEqual(host.merge.calls, [(2304*(1+ad), 1280)]*14)
        self.assertEqual(trace["layout"]["window_cells"], ORDER.argsort()[CELLS].tolist())
        self.assertEqual(trace["distance_sha256"], hashlib.sha256(distances).hexdigest())
        self.assertEqual(distances.dtype, np.dtype("<f4"))
        self.assertEqual(distances.shape, (14, 576, 4))
        self.assertEqual(tuple(writes), ("a", *[c+str(i) for c in "AFJ" for i in range(4)]))
        self.assertTrue(torch.equal(writes["a"], live["z"][CELLS]))
        self.assertTrue(torch.equal(host.merge.start[-2304:].view(576, 4, 1280), live["h32"][ORDER]))
        if not ad:
            self.assertIs(ref, cached)
        x = self.query.float()
        y = host.last.y[-2304:].view(576, 4, 1280)[ORDER.argsort()].float()
        z = live["h32"].float()
        for i, (q, r) in enumerate(((x, ref["h31"]), (z, ref["h32"]))):
            np.testing.assert_array_equal(distances[i], 1.-cosine_similarity(q, r.float(), dim=-1))
        checked = v.validate(json.loads(json.dumps(trace)), ad, CELLS)
        for index, mode in enumerate(tuple(writes)[1:], 2):
            shift = int(mode[1])
            update = {"A": y-x, "F": z-y, "J": z-x}[mode[0]]
            centered = update - update.mean(1, keepdim=True)
            source = [(i-shift) % 4 for i in range(4)]
            new = (z - centered[:, source]).bfloat16()
            expected = new[CELLS, :, :896].reshape(12, 3584)
            self.assertTrue(torch.equal(expected.view(torch.int16), writes[mode].view(torch.int16)))
            self.assertEqual(checked[f"{mode}_changed_rows"], 11)
            np.testing.assert_array_equal(distances[index], 1.-cosine_similarity(
                new.float(), ref["h32"].float(), dim=-1))
            true = (z - (z - centered).bfloat16().float()).flatten(1).norm(dim=1)
            dose = (z - new.float()).flatten(1).norm(dim=1)
            for scope, ids in (("all", slice(1, None)), ("selected", CELLS[1:])):
                err = dose[ids]/true[ids]-1
                self.assertEqual(checked[f"{mode}_{scope}_zero_true"], 1)
                self.assertAlmostEqual(checked[f"{mode}_{scope}_rms_rel"], float(err.square().mean().sqrt()))
                self.assertAlmostEqual(checked[f"{mode}_{scope}_max_abs_rel"], float(err.abs().max()))
        for keys, value in [(("layout", "cells"), CELLS[::-1]), (("blocks32",), 2),
                            (("merger_rows",), [2304]*12), (("replay_exact",), False),
                            (("writes", "J0"), trace["writes"]["a"]),
                            (("doses", "A1", "selected", "pre_max_abs_rel"), .05)]:
            bad = copy.deepcopy(trace)
            parent = bad
            for key in keys[:-1]:
                parent = parent[key]
            parent[keys[-1]] = value
            with self.assertRaises(AssertionError):
                v.validate(bad, ad, CELLS)

    def test_periodic_and_zero_change_are_retained(self):
        cached = Host().features(self.ref, None, v.TAPS)
        for period in (1, 2):
            q = self.query[:, :period].repeat(1, 4//period, 1)
            _, _, z, _, trace = v.encode(Host(), False, (self.ref,None), (q,None), cached, CELLS)
            self.assertTrue(torch.equal(z["J0"], z["J2"]))
            self.assertLess(v.validate(trace, False, CELLS)["distinct_natural"], len(v.MODES))
            if period == 1:
                self.assertEqual(set(trace["changed_rows"].values()), {0})
                self.assertTrue(torch.equal(z["J0"], z["a"]))

    def test_qwen(self):
        self.check_host(False)

    def test_ad(self):
        self.check_host(True)

    def test_reject_support_change_and_remove_hooks(self):
        host = Host()
        host.merge.spoil_support = True
        with self.assertRaises(AssertionError):
            v.encode(host, True, (self.ref, None), (self.query, None), None, CELLS)
        for module in [host.merge, *host.last.modules()]:
            self.assertFalse(module._forward_hooks or module._forward_pre_hooks)

    def test_reject_mlp_during_merger_replay(self):
        host = Host()
        def rerun(m, args):
            if m.calls:
                host.last.mlp(args[0])
        with host.merge.register_forward_pre_hook(rerun), self.assertRaises(AssertionError):
            v.encode(host, True, (self.ref, None), (self.query, None), None, CELLS)
        self.assertEqual(len(host.merge.calls), 1)

    def test_signed_zero_and_invalid_coordinates(self):
        zero = torch.zeros(1, dtype=v.BF)
        with self.assertRaises(AssertionError):
            v._exact(zero, -zero)
        for bad in [CELLS[::-1], CELLS[:11], CELLS[:11]+[576], [0]*12]:
            with self.assertRaises(AssertionError):
                v._layout(False, bad)

    def test_nonzero_shift_after_quantization_to_zero(self):
        target = torch.tensor([1., 1.])
        actual = torch.tensor([.5, 1.])
        d = v._dose(target, target, actual, torch.tensor([0., 1.]))
        self.assertEqual((int(d["zero_true"]), int(d["zero_moved"]), float(d["rms_rel"])), (1, 1, 0.))
