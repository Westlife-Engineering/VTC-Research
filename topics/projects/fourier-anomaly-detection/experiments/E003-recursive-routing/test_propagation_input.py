"""Synthetic, CPU-only R114 checks. No checkpoint, samples or GPU required."""
from __future__ import annotations

import base64
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

import propagation_input as pi
import propagation_worker as w
from frontend import Prompt
from runio import sha_tensor


R, M = list(range(192)), list(range(96, 288))


def pack(rgb):
    # Independent 14x14 raster patches, two identical time planes, four patches per cell.
    t = torch.from_numpy(rgb.copy()).to(torch.bfloat16)
    patches = t.reshape(24, 2, 14, 24, 2, 14, 3).permute(0, 3, 1, 4, 6, 2, 5)
    return patches.unsqueeze(-3).expand(-1, -1, -1, -1, -1, 2, -1, -1).reshape(pi.PATCH)


class Matching(unittest.TestCase):
    def test_patch_groups_and_norm(self):
        q = torch.zeros(pi.PATCH, dtype=torch.bfloat16)
        d = q.clone()
        d[95, -1] = 8
        d[96, 0], d[99, -1] = 3, -4
        d[-1, -1] = 2
        distances = pi.cost(q, d)
        expected = np.zeros(576)
        expected[[23, 24, 575]] = [64, 25, 4]
        np.testing.assert_array_equal(distances, expected)
        self.assertEqual(distances.dtype, np.float64)
        modified = pi.replace_pixels(q, d, [575, 24])
        self.assertEqual(float(modified[95, -1]), 0.)
        self.assertEqual(float(modified.square().sum()), 29.)
        self.assertEqual(float(q.sum()), 0.)
        self.assertEqual(float(d[95, -1]), 8.)
        with self.assertRaises(ValueError):
            pi.cost(q.float(), d)
        with self.assertRaises(ValueError):
            pi.replace_pixels(q, d[:-1], [0])
        d[96, 0] = torch.nan
        with self.assertRaises(ValueError):
            pi.cost(q, d)

    def test_independent_rgb_order(self):
        rng = np.random.default_rng(114)
        q, d = rng.integers(0, 256, size=(2, 672, 672, 3), dtype=np.uint8)
        ids = [575, 0, 24, 23, 302]
        view = pi.replace_rgb(q, d, ids)
        w.same(pack(view), pi.replace_pixels(pack(q), pack(d), ids))
        np.testing.assert_array_equal(view[27, 671], d[27, 671])
        np.testing.assert_array_equal(view[28, 671], q[28, 671])

    def test_global_optimum_per_stratum(self):
        lengths = np.full(576, 99.)
        lengths[:5] = [6, 4, 5, 20, 1]
        # A perfect pair outside the stratum must not be used.
        lengths[100] = 6
        target = [288, 0, 192, 96, 1]
        plan = pi.choose_cost(lengths**2, R, M, target)
        self.assertEqual(plan["status"], "ok")
        self.assertEqual([s["code"] for s in plan["strata"]], list(pi.CODES))
        self.assertEqual([s["hit_n"] for s in plan["strata"]], [1, 1, 2, 1])
        self.assertEqual(plan["pairs"], [[288, 289], [192, 193], [1, 4], [0, 2], [96, 97]])
        self.assertEqual(plan["control"], [2, 4, 97, 193, 289])
        self.assertEqual((plan["mismatch_sq"], plan["max_gap"]), (10., 3.))
        self.assertEqual(plan["treated_sq"]-plan["control_sq"], 26.)
        self.assertEqual(plan, pi.choose_cost((lengths**2).tolist(), R, M, target[::-1]))
        json.dumps(plan, allow_nan=False)

    def test_all_or_none(self):
        d = np.ones(576)
        target = list(range(49))+[288]
        plan = pi.choose_cost(d, R, M, target)
        self.assertEqual(plan["status"], "insufficient_controls")
        self.assertEqual(plan["treated"], target)
        self.assertEqual((plan["control"], plan["pairs"]), ([], []))
        self.assertEqual(plan["treated_sq"], 50.)
        self.assertTrue(all(plan[k] is None for k in ("mismatch_sq", "control_sq", "max_gap")))
        self.assertEqual(plan["strata"][2]["pool_n"], 47)
        equal = pi.choose_cost(d, R, R, [0])
        self.assertEqual(equal["control"], [1])
        self.assertEqual([v["status"] for v in equal["strata"]],
                         ["no_hit", "empty_allowed", "empty_allowed", "ok"])
        for bad in ([], [576], [1, 1], [True], [0.]):
            with self.assertRaises(ValueError):
                pi.choose_cost(d, R, M, bad)
        with self.assertRaises(ValueError):
            pi.choose_cost(d, R[::-1], M, [0])
        with self.assertRaises(ValueError):
            pi.choose_cost(d.astype(np.float32), R, M, [0])

    def test_complement_and_payload(self):
        q = torch.zeros(pi.MERGER, dtype=torch.bfloat16)
        new = torch.ones_like(q)
        new[0, 2] = -0.
        new[575, 5] = 3.
        joined = pi.split_merger(q, new, [575, 0], [16, 53])
        reverse = pi.split_merger(q, new, [53, 16], [0, 575])
        expected = new.clone()
        expected[[0, 575, 16, 53]] = q[[0, 575, 16, 53]]
        w.same(joined["common"], expected)
        w.same(reverse["common"], expected)
        self.assertFalse(torch.equal(joined["far"], reverse["far"]))
        for partner in ([1], [575, 1], [3, 3], []):
            with self.assertRaises(ValueError):
                pi.split_merger(q, new, [0, 575], partner)
        w.same(joined["local"][[0, 575]], new[[0, 575]])
        w.same(joined["far"][[0, 575]], q[[0, 575]])
        w.same(joined["local"][1:-1], q[1:-1])
        w.same(joined["far"][1:-1], new[1:-1])
        w.same(joined["both"], new)
        encoded = base64.b64encode(pi.local_bytes(new, [575, 0])).decode("ascii")
        w.same(pi.decode_local(encoded, [0, 575]), new[[0, 575]])
        with self.assertRaises(ValueError):
            pi.decode_local(encoded, [0])
        with self.assertRaises(AssertionError):
            w.same(q[0:1], -q[0:1])


class Merger(nn.Module):
    def forward(self, x):
        # Deliberately propagate one changed input to every output.
        values = x.reshape(576, 4).float().mean(1)
        return (values+values.max()).to(torch.bfloat16)[:, None].repeat(1, 3584)


class Tower(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed = nn.Identity()
        self.blocks = nn.ModuleList(nn.Identity() for _ in range(32))
        self.fullatt_block_indexes = [7, 15, 23, 31]
        self.merger = Merger()
        self.window = torch.arange(576).roll(17)
        self.calls = 0
        self.skip = False

    def forward(self, pixels, grid):
        self.calls += 1
        x = self.patch_embed(pixels)[:, 0].reshape(576, 4)[self.window].reshape(2304, 1)
        for i, layer in enumerate(self.blocks):
            if self.skip and i == 5:
                continue
            x = layer(x)
        return self.merger(x)[self.window.argsort()]


def fixture():
    vi = Tower()
    host = SimpleNamespace(vi=vi, inverse=lambda shape: vi.window.argsort())
    q = torch.zeros(pi.MERGER, dtype=torch.bfloat16)
    p = Prompt(torch.arange(613)[None, :], torch.ones((1, 613), dtype=torch.long),
               torch.arange(613)[None, None, :].repeat(3, 1, 1),
               torch.zeros((1, 613, 3584), dtype=q.dtype), q, (24, 24), torch.arange(576)+15,
               0, {}, None, w.GRID, "")
    def src(a):
        px = torch.full(pi.PATCH, a, dtype=torch.bfloat16)
        return w.Source(px, torch.tensor(w.GRID), None, dict(pixels_sha=sha_tensor(px),
                                                          visual_sha=sha_tensor(q)))
    return host, p, src(0), [src(1), src(2)]


def fake_score(host, p, ids, audit=False):
    active = torch.ones(613, dtype=torch.bool)
    if ids is not None:
        active[p.qpos] = False
        active[p.qpos[ids]] = True
    yes = -float(p.hidden[0, active, 0].float().sum())
    return yes+1., yes, -1., p.pos[:, :, active]


class Interventions(unittest.TestCase):
    def test_scope(self):
        plain = dict(role="A", label=0, tiny=False)
        other = dict(plain, label=1, target=[[1], [1.]])
        self.assertIsNone(w.intervention_target(plain, True))
        self.assertIsNone(w.intervention_target(other, False))
        self.assertEqual(w.intervention_target(other, True), [1])
        self.assertEqual(w.intervention_target(dict(other, tiny=True), False), [1])
        with self.assertRaises(AssertionError):
            w.intervention_target(dict(plain, role="calibration"), True)

    def test_tower_observation_and_cleanup(self):
        host, p, src, donors = fixture()
        z, evidence = w.rerun(host, src, donors[0], [24], p.query)
        self.assertEqual(evidence["physical"], [2304]*34+[576])
        self.assertEqual(evidence["changed"], list(range(576)))
        self.assertEqual(z[:, 0].argmax().item(), 24)
        self.assertEqual(sha_tensor(z[[24]]), evidence["local_sha"])
        host.inverse = lambda shape: torch.arange(576)
        with self.assertRaises(AssertionError):
            w.rerun(host, src, donors[0], [24], p.query)
        host.vi.skip = True
        with self.assertRaises(AssertionError):
            w.rerun(host, src, donors[0], [24], p.query)
        for module in host.vi.modules():
            self.assertFalse(module._forward_pre_hooks or module._forward_hooks)

    def test_drop_witness_rejects_wrong_tower_and_order(self):
        _, p, _, _ = fixture()
        grid = {"R": [0,1,2,3,4], "M": [1,3], "F": []}
        pair = {"treated":[1], "control":[3]}
        z = p.query.clone()
        z[:, 0] = torch.arange(576, dtype=z.dtype)
        witness = w.switch(p, z)
        result = {}
        for a, idx in grid.items():
            keep = [i for i in (idx or list(range(576))) if i not in (1,3)]
            result[a] = dict(k=len(keep), control=dict(active_sha=sha_tensor(z[keep])) if keep else None)
        w.attest_drop(witness, grid, pair, result, "control")
        with self.assertRaises(AssertionError):
            w.attest_drop(p, grid, pair, result, "control")
        result["R"]["control"]["active_sha"] = sha_tensor(z[[4,2,0]])
        with self.assertRaises(AssertionError):
            w.attest_drop(witness, grid, pair, result, "control")

    def test_drop_empty_does_not_read_full(self):
        pair = dict(treated=[1,3], control=[2,4])
        grid = {"R": [1,2,3,4]}
        row = w.drop_read(None, None, grid, pair, 0, "base")
        for key in ("control","treated"):
            w.drop_read(None, None, grid, pair, 0, key, row)
        self.assertEqual(row, dict(R=dict(k=0, base=None, control=None, treated=None)))

    @patch("carrier_worker.score", new=fake_score)
    def test_three_layouts_and_real_reuse(self):
        host, p, src, donors = fixture()
        grid = {"R": R, "M": M}
        result = w.measure(host, p, src, donors, grid, [575], False)
        self.assertEqual(host.vi.calls, 4)
        self.assertLess(result["primary"], 69)
        for swap in result["swaps"]:
            self.assertEqual(swap["control"], [288])
            self.assertEqual(swap["drop"]["F"]["k"], 574)
            self.assertEqual(swap["drop"]["R"]["base"], result["base"]["R"])
            self.assertEqual(swap["drop"]["M"]["base"], result["base"]["M"])
            for side in ("treated", "control"):
                scores = swap[side+"_scores"]
                for key in ("R", "M"):
                    self.assertEqual(scores[key]["local"], result["base"][key])
                    self.assertEqual(scores[key]["far"], scores[key]["both"])
                    self.assertEqual(scores[key]["common"], scores[key]["far"])
                    self.assertEqual(swap["drop"][key][side], scores[key]["common"])
                self.assertNotEqual(scores["F"]["common"]["active_sha"], scores["F"]["far"]["active_sha"])
                tower = swap[side+"_tower"]
                self.assertEqual(tower["visual_sha"], scores["F"]["both"]["active_sha"])
                restored = p.query.clone()
                restored[swap[side]] = pi.decode_local(tower["local_b64"], swap[side])
                self.assertEqual(sha_tensor(restored), scores["F"]["local"]["active_sha"])
        json.dumps(result, allow_nan=False)
        audit = w.measure(host, p, src, donors, grid, [575], True)
        self.assertEqual((audit["primary"], host.vi.calls), (69, 8))
        self.assertEqual(audit["swaps"][0]["treated_scores"]["R"]["local"]["readout_arm"],
                         "0/treated/R/local")
        for target in (None, list(range(49))):
            skipped = w.measure(host, p, src, donors, grid, target, False)
            self.assertEqual((skipped["primary"], host.vi.calls), (3, 8))
            self.assertEqual(len(skipped["swaps"]), 0 if target is None else 2)
            for swap in skipped["swaps"]:
                self.assertIsNone(swap["drop"])
                self.assertTrue(all(swap[side+k] is None for side in ("treated", "control")
                                    for k in ("_tower", "_scores")))


if __name__ == "__main__":
    unittest.main()
