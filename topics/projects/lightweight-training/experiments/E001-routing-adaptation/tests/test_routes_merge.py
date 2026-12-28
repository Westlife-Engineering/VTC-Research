"""B2 budget, coverage floor, anchor and representation checks."""
import json
import unittest

import torch

from lt.routes import Routes
from lt.routes_merge import MERGE_NAMES, _geometry, merge_slot


def fake():
    return dict(z=torch.randn(256, 48).bfloat16(), h16=torch.randn(256, 4, 32), hw=(16, 16))


class MergeTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.run = Routes(fake(), [fake()])

    def test_alignment(self):
        run = self.run
        for k in (16, 36, 64):
            arms = {name: merge_slot(run, name, k) for name in MERGE_NAMES}
            for name, slot in arms.items():
                anchors = slot["idx"].tolist()
                self.assertEqual(len(anchors), k)
                self.assertEqual(sorted(set(anchors)), anchors)
                self.assertEqual(slot["z"].shape, (k, 48))
                self.assertEqual(slot["z"].dtype, run.z.dtype)
                self.assertEqual(sorted(i for g in slot["sources"] for i in g), list(range(256)))
                json.dumps(slot["meta"], allow_nan=False)
                for i, (g, anchor) in enumerate(zip(slot["sources"], anchors, strict=True)):
                    self.assertIn(anchor, g)
                    peak = max(g, key=run.wide.__getitem__)
                    self.assertEqual(slot["meta"]["peaks"][i], peak)
                    if name not in ("merge_avg", "merge_mean"):
                        self.assertEqual(anchor, peak)
                    expected = run.wide[peak] if name != "merge_avg" else sum(run.wide[j] for j in g)/len(g)
                    self.assertAlmostEqual(slot["meta"]["selected_wide"][i], expected)
                if name.startswith("reserve"):
                    for group in _geometry(k)[0]:
                        self.assertTrue(set(group).intersection(anchors))
                if name.endswith("_peak"):
                    self.assertTrue(torch.equal(slot["z"], run.z[anchors]))
            for name in ("merge_avg", "merge_mean"):
                self.assertTrue(torch.equal(run.route("pool", k)["z"], arms[name]["z"]))
            for prefix, base in (("merge", "merge_anchor"), ("reserve", "reserve_mean")):
                a, b, c = arms[base], arms[prefix+"_peak"], arms[prefix+"_mix"]
                self.assertTrue(torch.equal(a["idx"], b["idx"]) and torch.equal(b["idx"], c["idx"]))
                self.assertEqual(a["sources"], b["sources"])
                self.assertEqual(a["sources"], c["sources"])
                self.assertEqual(a["meta"]["selected_wide"], c["meta"]["selected_wide"])
                weight = torch.tensor(c["meta"]["peak_mix"])[:, None]
                expected = torch.lerp(a["z"].float(), b["z"].float(), weight).bfloat16()
                self.assertTrue(torch.equal(c["z"], expected))

    def test_weight_controls(self):
        for k in (16, 36, 64):
            true = merge_slot(self.run, "merge_mix", k)
            perm = merge_slot(self.run, "merge_roll", k)
            half = merge_slot(self.run, "merge_half", k)
            single = merge_slot(self.run, "merge_single", k)
            for slot in (perm, half, single):
                self.assertEqual(true["sources"], slot["sources"])
                self.assertTrue(torch.equal(true["idx"], slot["idx"]))
                self.assertEqual(true["meta"]["selected_wide"], slot["meta"]["selected_wide"])
            m = true["meta"]["peak_mix"]
            self.assertEqual(perm["meta"]["peak_mix"], m[k//2:] + m[:k//2])
            self.assertEqual(half["meta"]["peak_mix"], [.5]*k)
            self.assertEqual(sum(single["meta"]["peak_mix"]), 1)
            self.assertFalse(torch.equal(perm["z"], true["z"]))

    def test_tied_and_strong_patch(self):
        run = self.run
        run.wide = [0.]*256
        for k in (16, 36, 64):
            empty = merge_slot(run, "reserve_mix", k)
            self.assertEqual(empty["meta"]["peak_mix"], [0.]*k)
            self.assertEqual(empty["sources"], merge_slot(run, "reserve_peak", k)["sources"])
        run.wide[255] = .9
        for name in ("merge_mix", "reserve_mix"):
            slot = merge_slot(run, name, 16)
            self.assertEqual(slot["idx"][-1].item(), 255)
            self.assertTrue(torch.equal(slot["z"][-1], run.z[255]))
            self.assertEqual(slot["meta"]["selected_wide"][-1], .9)

    def test_bad_grid_or_budget(self):
        for k in (0, 8, 17, 72):
            with self.assertRaises(ValueError):
                merge_slot(self.run, "reserve_peak", k)
        with self.assertRaises(ValueError):
            merge_slot(Routes(fake(), []), "merge_peak", 16)
