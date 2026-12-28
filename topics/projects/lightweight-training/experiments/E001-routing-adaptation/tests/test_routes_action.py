"""Direct expansion and matched density controls for B5."""
import json
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from lt.evidence import add_evidence
from lt.routes import Routes
from lt.routes_action import (ACTION_NAMES, BUDGET, CANDIDATES, GROUPS, _boundary, _candidate_plan,
                              action_features, action_slot, choose_action)
from lt.routes_merge import merge_slot


def fake():
    return dict(z=torch.randn(256, 48).bfloat16(), h16=torch.randn(256, 4, 32).bfloat16(), hw=(16, 16))


class TestAction(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.run = Routes(fake(), [fake()])

    def test_edge_and_corner(self):
        z = self.run.z
        centers = torch.stack([z[list(g)].float().mean(0) for g in GROUPS])
        expected = []
        for i in range(64):
            y, x = divmod(i, 8)
            neighbors = [j for j in range(64) if abs(y-j//8)+abs(x-j%8) == 1]
            expected.append(float((1-F.cosine_similarity(centers[i:i+1], centers[neighbors])).mean()))
        np.testing.assert_allclose(_boundary(z), expected, atol=2e-7)
        strength = np.zeros(256)
        for cell, value in [(0, 1.), (9, .8), (1, .8), (63, .7), (18, .65)]:
            strength[GROUPS[cell][-1]] = value
        edge = np.zeros(64)
        edge[[0, 1, 9]] = 2.
        edge[63] = 1.
        plan = _candidate_plan(strength, edge, 7)
        self.assertEqual([plan["cells"][a] for a in ("primary", *CANDIDATES)], [0, 1, 63, 63])
        self.assertEqual(plan["canonical"]["edge"], "second")
        self.assertEqual(choose_action(plan, .7), "near")
        self.assertEqual(choose_action(plan, .69), "second")

    def test_zero_and_repeatable_random(self):
        p = _candidate_plan(np.zeros(256), np.zeros(64), 222)
        self.assertEqual(choose_action(p, 0.), "near")
        self.assertFalse(p["features"]["valid"])
        self.assertEqual([p["cells"][a] for a in ("primary", *CANDIDATES)], [0, 1, 2, 2])
        plan = action_features(self.run)
        clone = Routes(self.run.q, list(self.run.refs))
        self.assertEqual(plan, action_features(clone))
        cells = plan["cells"]
        y, x = divmod(cells["primary"], 8)
        def distance(i):
            return max(abs(i//8-y), abs(i%8-x))
        self.assertGreater(distance(cells["random"]), 0)
        for a in CANDIDATES:
            self.assertEqual(distance(cells[a]), distance(cells[a+"_random"]))

    def test_real_reveal(self):
        for prefix in ("action_", "action_local_"):
            stop = action_slot(self.run, prefix+"stop", 67)
            for a, k in BUDGET.items():
                slot = self.run.route(prefix+a, k)
                idx, sources = slot["idx"].tolist(), slot["sources"]
                self.assertEqual(idx, sorted(set(idx)))
                self.assertEqual(k, len(idx))
                self.assertEqual(sorted(i for g in sources for i in g), list(range(256)))
                self.assertEqual(slot["meta"]["cost"]["total_if_reference16"], k+16)
                self.assertEqual([g[0] for g in sources], idx)
                self.assertEqual(sum(len(g) == 1 for g in sources), 4*((k-64)//3))
                if k == 70:
                    self.assertEqual(slot["meta"]["opened"][:1], stop["meta"]["opened"])
                    self.assertTrue(set(stop["idx"].tolist()).issubset(idx))
                z = torch.stack([self.run.z[g].float().mean(0) for g in sources]).bfloat16()
                self.assertTrue(torch.equal(slot["z"], z))
                scalar = [max(self.run.wide[j] for j in g) for g in sources]
                self.assertEqual(slot["meta"]["selected_wide"], scalar)
                extra = add_evidence(self.run, slot, "map")["extra"]
                torch.testing.assert_close(extra[:, 0], torch.tensor(scalar))
                self.assertEqual(extra.shape, (k, 8))
                json.dumps(slot["meta"], allow_nan=False)
        base = merge_slot(self.run, "merge_mean", 64)
        trial = action_slot(self.run, "action_base", 64)
        for key in ("z", "idx"):
            self.assertTrue(torch.equal(base[key], trial[key]))
        self.assertEqual(base["meta"]["selected_wide"], trial["meta"]["selected_wide"])

    def test_density_control(self):
        for name in ACTION_NAMES:
            if not name.endswith("_repeat"):
                continue
            k = 67 if name.endswith("stop_repeat") else 70
            true = action_slot(self.run, name.removesuffix("_repeat"), k)
            repeat = action_slot(self.run, name, k)
            self.assertTrue(torch.equal(true["idx"], repeat["idx"]))
            for s in (true, repeat):
                add_evidence(self.run, s, "map")
            self.assertTrue(torch.equal(true["extra"], repeat["extra"]))
            cell = list(GROUPS[repeat["meta"]["repeated"]])
            changed = (true["z"] != repeat["z"]).any(1)
            self.assertEqual(repeat["idx"][changed].tolist(), cell)
            self.assertEqual([s for i, s in enumerate(repeat["sources"]) if changed[i]], [cell]*4)
            mean = self.run.z[cell].float().mean(0).bfloat16()
            self.assertTrue(torch.equal(repeat["z"][changed], mean.expand(4, -1)))

    def test_exact_aliases(self):
        self.run.wide = [0.] * 256
        self.run.z.fill_(0.)
        second, edge = [action_slot(self.run, "action_"+a, 70) for a in ("second", "edge")]
        for key in ("z", "idx"):
            self.assertTrue(torch.equal(second[key], edge[key]))
        self.assertEqual(second["sources"], edge["sources"])
        self.assertTrue(second["meta"]["plan"]["features"]["edge_equals_second"])

    def test_reject_malformed(self):
        for name, k in (("action_stop", 64), ("action_near", 67), ("action_base_repeat", 64)):
            with self.assertRaises(ValueError):
                action_slot(self.run, name, k)
        for refs in ([], [fake(), fake()]):
            with self.assertRaises(ValueError):
                action_slot(Routes(self.run.q, refs), "action_base", 64)
        with self.assertRaises(ValueError):
            _candidate_plan([np.nan]*256, np.zeros(64), 12)
        with self.assertRaises(ValueError):
            choose_action(action_features(self.run), 1.5)
