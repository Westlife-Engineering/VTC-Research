"""CPU checks for the isolated residual design pilot and paired readouts."""
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from diagnostics import residual, residual_summary, runner
from diagnostics.editplan import DIVISORS
from diagnostics.panel import replay_plan
from test_effects import _result
import test_editplan


class ResidualTests(unittest.TestCase):
    def test_only_design_quick_and_the_single_editor_slot_enter_the_runner(self):
        panel = SimpleNamespace(sha=runner.DESIGN_SHA)
        names = [f"view-{n}" for n in range(8)]
        final = {"replay": "frozen"}
        record = {"head": "global", "epoch": 4}
        host = object()
        head = object()
        with (patch.object(residual, "output_folder", return_value=Path("unused")),
              patch.object(residual, "design", return_value=(panel, names, -.875, 0.)),
              patch.object(residual, "host_components", return_value=(lambda: host, runner.HOST_SHA)),
              patch.object(residual, "terminal", return_value=(Path("formal"), final)),
              patch.object(residual, "checkpoint", return_value=record) as checkpoint,
              patch.object(residual.valgate, "restore", return_value=head) as restore,
              patch.object(torch.cuda, "is_available", return_value=True),
              patch.object(torch.cuda, "device_count", return_value=1),
              patch.object(torch.cuda, "max_memory_allocated", return_value=0),
              patch.object(torch.cuda, "max_memory_reserved", return_value=0),
              patch.object(residual, "sha", return_value="protocol-hash"),
              patch.object(residual, "put") as write,
              patch.object(runner, "execute_image", return_value={"initial": 12, "repeats": 3}) as execute):
            residual.run("global", False)
        checkpoint.assert_called_once_with(Path("formal"), final, "global")
        restore.assert_called_once_with(Path("formal"), final, "global", torch.device("cuda:0"))
        self.assertEqual([call.args[4] for call in execute.call_args_list], names)
        self.assertTrue(all(call.args[:4] == (host, None, head, panel) and call.args[5] == ("s0",)
                            for call in execute.call_args_list))
        protocol = write.call_args_list[0].args[1]
        self.assertEqual((protocol["schema"], protocol["role"], protocol["scope"], protocol["checkpoint"]),
                         (residual.SCHEMA, "design", "quick", record))
        self.assertNotEqual(residual.JOBS, residual_summary.receipts.BASE)

    def test_reject_review_before_loading_main_predictions(self):
        panel = SimpleNamespace(sha=runner.DESIGN_SHA)
        protocol = dict(schema=runner.SCHEMA, scope="quick", cohort_sha256=panel.sha, sealed=True)
        with (patch.object(residual_summary, "launcher", return_value=(None, None, {}, protocol, None, None)),
              patch.object(residual_summary.receipts, "collect") as collect):
            with self.assertRaisesRegex(ValueError, "eight-view design-quick"):
                residual_summary.load_pointwise(None, panel, [], -.875, 0., {})
        collect.assert_not_called()


class PairedReadoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture = type("ResidualFixture", (test_editplan.EditPlanTests,), {})
        fixture.setUpClass()
        cls.addClassCleanup(fixture.doClassCleanups)
        cls.fixture = fixture()

    def item(self, *, residual_head=False, normal=False, replay_change=False):
        fixture = self.fixture
        starts = {("s0", d): tuple(range(576 - 576 // d, 576) if residual_head else range(576 // d))
                  for d in DIVISORS}
        if normal:
            plan = fixture.build(fixture.normal, fixture.visible, starts)
        else:
            plan = fixture.build(fixture.visible, fixture.normal, starts)
        plan["pair"]["visible_area_bin"] = "tiny"
        kind, labels, truth = "binary", ("Yes", "No"), "No" if normal else "Yes"
        selected = {start["path_id"] for start in plan["starts"]}
        answers = {}
        for path, keep in plan["unique"].items():
            positive = path in selected and residual_head
            raw, score = ("Yes", 1.) if positive else ("No", -1.)
            answers[path] = _result(keep, (24, 24), labels, raw, score) | {"first_hash": raw}
        flags = replay_plan(plan, answers, labels, 0., 0.)
        replays = {path: [deepcopy(answers[path]) for _ in range(3)] for path in flags["paths"]}
        if replay_change:
            replays["full"][1].update(raw_response="Yes")
        question = dict(question_id=plan["view_id"] + "-q", kind=kind, labels=labels, truth=truth,
                        answers=answers, replays=replays)
        return dict(plan=plan, questions=[question], category="part", micro=not normal)

    def test_readouts_use_budgeted_raster_rows_seed_average_and_shared_scope(self):
        left = [self.item(), self.item(normal=True)]
        right = [self.item(residual_head=True, replay_change=True), self.item(residual_head=True, normal=True)]
        reports = defaultdict(list)
        verified = residual_summary.summarize_rows(left, right, "local", 0., 0.,
                                                    lambda table, row: reports[table].append(row))
        self.assertEqual(verified["full_paths"], 2)
        by_budget = {row["divisor"]: row for row in reports["selection"] if row["visibility"] == "visible"}
        self.assertEqual({d: row["k"] for d, row in by_budget.items()}, {3: 192, 8: 72})
        self.assertEqual([r["target_rows_retained"] for r in by_budget[8]["readings"]], [2, 0])
        self.assertEqual(by_budget[8]["common_rows"], 0)
        self.assertTrue(all(row["geometry"] == "paired-sham" for row in reports["selection"]
                            if row["visibility"] == "normal"))
        check = next(row for row in reports["readouts"] if row["subset"] == "paired-heads"
                     and row["divisor"] == 8 and row["visibility"] == "visible")
        self.assertEqual(check["initial"]["transitions"]["strict"]["wrong_to_right"], 1)
        self.assertEqual(check["initial"]["transitions"]["tau"]["wrong_to_right"], 1)
        main_comparisons = [row for row in reports["readouts"] if row["subset"] == "exact-common"
                            and row["name"] == "full-vs-original" and row["visibility"] == "visible"]
        self.assertEqual(len(main_comparisons), 4)
        self.assertTrue(all(row["initial"]["n"] == 1 and row["sensitivity_n"] == 0
                            and row["initial"]["bootstrap_draws"] == 0 for row in main_comparisons))

    def test_reject_shared_path_with_different_host_input(self):
        left = self.item()
        right = self.item(residual_head=True)
        right["questions"][0]["answers"]["full"]["pre_position_hash"] = "different"
        with self.assertRaisesRegex(ValueError, "same raster path"):
            residual_summary.summarize_rows([left], [right], "local", 0., 0., lambda *_: None)
