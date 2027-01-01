import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

import r3_audit as audit
import routing_extra as extra


class R3AuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def fixture(self):
        cells = 128
        positives = torch.zeros(cells, dtype=torch.bool)
        positives[64:] = True
        features = torch.zeros(2, cells, 4)
        features[0, :, 0] = 1
        features[1, :, 0] = -1
        first = torch.full((cells,), .5)
        first[positives] = 1
        second = 1-first
        distances = torch.stack((first, second))
        init = extra.R3Head()
        mid = extra.R3Head()
        trained = extra.R3Head()
        with torch.no_grad():
            for head, strength in ((mid, .5), (trained, 1.0)):
                head.network[0].weight.zero_()
                head.network[0].bias.zero_()
                head.network[0].weight[0, 0] = 1
                head.network[2].weight[0, 0] = strength
        return SimpleNamespace(distances=distances, features=features), {0: init, 96: mid, 192: trained}, positives

    def test_equal_decomposition_pair_loss_and_stable_topk(self):
        inputs, heads, positives = self.fixture()
        record, detail = audit.metrics(inputs, heads, positives)
        self.assertAlmostEqual(record["losses"]["equal"], math.log(2), places=6)
        self.assertLess(record["losses"]["final"], record["losses"]["step96"])
        self.assertLess(record["losses"]["step96"], record["losses"]["equal"])
        scores = heads[192](inputs)
        expected = F.softplus((scores[~positives][None, :] - scores[positives][:, None]) / .1).mean()
        self.assertAlmostEqual(record["losses"]["final"], expected.item())
        self.assertEqual(record["top_k"]["16"]["idx"]["equal"], list(range(16)))
        self.assertEqual(record["top_k"]["64"]["positive"]["final"], 64)
        self.assertEqual(record["top_k"]["16"]["added_positive"], 16)
        self.assertEqual(record["top_k"]["16"]["removed_positive"], 0)
        np.testing.assert_allclose(detail[:,0].detach()*detail[:,1].detach(), detail[:,3].detach(), atol=1e-7)

    def test_aggregation_uses_pooled_positive_denominator(self):
        inputs, heads, positives = self.fixture()
        first, a = audit.metrics(inputs, heads, positives)
        positives[80:] = False
        second, b = audit.metrics(inputs, heads, positives)
        rows = [dict(positive_cells=64, modes={m: first for m in audit._MODES}),
                dict(positive_cells=16, modes={m: second for m in audit._MODES})]
        arrays = {m: torch.stack((a, b)).detach().numpy() for m in audit._MODES}
        metrics = audit.summarize(rows, arrays)
        top = metrics["r2"]["top_k"][16]
        self.assertEqual(top["positive_denominator"], 80)
        self.assertEqual(top["positive"]["final"], 32)
        self.assertEqual(top["pooled_recall"]["final"], .4)
        self.assertEqual(metrics["r2"]["reference_distance_strata"]["gap_gt_0.03"]["cells"], 128)

    def test_quota_honors_session_limit_and_marker(self):
        with TemporaryDirectory() as directory, patch.object(audit.e, "ROOT", Path(directory)):
            ops = Path(directory)/".ops-20270101"
            ops.mkdir()
            latest = ops/"latest.json"
            latest.write_text('{"remaining":20,"session":{"remaining":1.0}}')
            with self.assertRaisesRegex(SystemExit, "1%"):
                audit.check_quota()
            latest.write_text('{"remaining":20}')
            audit.check_quota()
            (ops/"LOW").touch()
            with self.assertRaisesRegex(SystemExit, "LOW"):
                audit.check_quota()

    def test_dev1_four_support_manifest_checks_only_the_locked_ab_prefix(self):
        row = dict(group_id="g", view_id="v", refs=[("", name, "") for name in "ABCD"])
        layout = {}
        budgets = {}
        results = {mode: {"top_k": {}} for mode in audit._MODES}
        for k in (16, 64):
            cells = list(range(k))
            budgets[str(k)] = {"idx": {name: cells for name in ("r2", "equal", "r3")}}
            for mode, arms in audit._GPU_ARMS.items():
                results[mode]["top_k"][str(k)] = {"idx": {name: cells for name in arms}}
                for name, suffix in arms.items():
                    layout[f"k{k}.{suffix}"] = {"g": dict(
                        idx=cells, view_id="v", router_support_ids=["A", "B"], score_sha=suffix,
                    )}
        neighbor = dict(view_id="v", router_support_ids=["A", "B"], r2="r2_ab", r3="r3_r2",
                        budgets=budgets, r3_mean_abs_weight_change=0., r3_max_abs_weight_change=0.,
                        r3_mean_score_change=0.)
        evidence = {"r2": np.zeros((256, 5), dtype=np.float32)}
        run = SimpleNamespace(layout=layout)
        result = audit._gpu_dev1(row, results, evidence, run, neighbor)
        self.assertEqual(result["r2:K16:final:exchanged_slots"], 0)
        self.assertEqual(result["r2_mean_score_change_abs_error"], 0.)
