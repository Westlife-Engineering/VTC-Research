"""Synthetic paired counts and evidence guards."""
import unittest
from unittest.mock import patch

import engine as e
from lt.score_io import NONE
from quality import Panel
from utilization import Pair, summarize


_FIELDS = ("vis", "type", "loc")
_SPECIFICS = ("correct", "wrong", NONE)
_BASE_VISIBLE = (
    ((-1, 0), ("A", [4, 1, 0]), ("A", [4, 1, 0])),
    ((2, 0), ("C", [3, 1, 4]), ("B", [1, 4, 0])),
    ((5, 0), ("A", [4, 1, 0]), ("A", [4, 1, 0])),
    ((5, 0), ("?", [4, 1, 0]), ("C", [3, 1, 4])),
    ((2, 0), ("A", [4, 1, 0]), ("A", [4, 1, 0])),
    ((5, 0), ("C", [1, 3, 4]), ("B", [1, 4, 0])),
)
_OTHER_VISIBLE = (
    ((5, 0), ("A", [4, 1, 0]), ("A", [4, 1, 0])),
    ((5, 0), ("A", [4, 1, 0]), ("A", [4, 1, 0])),
    ((5, 0), ("B", [1, 4, 0]), ("C", [3, 1, 4])),
    ((-1, 0), ("A", [4, 1, 0]), ("B", [1, 4, 0])),
    ((-1, 0), ("A", [4, 1, 0]), ("A", [4, 1, 0])),
    ((5, 0), ("C", [1, 3, 4]), ("B", [1, 4, 0])),
)


def fixture():
    panel = Panel("dev1", 42, False, [])
    visible_answers = {"base": _BASE_VISIBLE, "other": _OTHER_VISIBLE}
    states = ("visible",) * len(_BASE_VISIBLE) + ("normal",) * 10 + ("invisible",)
    masks = {}
    for arm in visible_answers:
        panel.specs[arm] = dict(k=16, mode="wide", which="AB", model=dict(native=True))
        panel.layout[arm], panel.pred[arm] = {}, {}
    for i, state in enumerate(states):
        visible = state == "visible"
        group, view = f"group-{i}", f"view-{i}"
        if visible:
            masks[group] = dict(cells={0 if i < 4 else 20: 1})
        row = dict(group_id=group, view_id=view, visibility=state, support_view_ids=["ref-a"],
                   refs=[("a", "ref-a"), ("b", "ref-b")],
                   mask_pixels=int(visible), code="correct", loc="correct", questions={})
        panel.rows.append(row)
        for arm, outputs in visible_answers.items():
            layout_id = f"{i}-{arm}"
            selected = list(range(16))
            panel.layout[arm][group] = dict(
                arm=arm, group_id=group, view_id=view, router_support_ids=["ref-a", "ref-b"],
                llm_support_ids=["ref-a"], shot=2, idx=selected, raw=e.sha("raw"), score_sha=e.sha("score"),
                a_sha256=e.sha("a"), grid_coords=[[0] * 16, [0] * 16, selected[:]],
                layout_id=layout_id, input_sha256=e.sha("input"),
            )
            for j, field in enumerate(_FIELDS):
                options = ("Yes", "No") if j == 0 else _SPECIFICS
                letters = "ABC"[:len(options)]
                target = 0 if visible else len(options) - 1
                qid = f"{group}-{field}"
                q = dict(question_id=qid, prompt=qid, letters=letters, option_ids=dict(zip(letters, options)),
                         target=target, answer=letters[target], semantic_answer=options[target])
                row["questions"][field] = q
                if j == 0:
                    logits = list(outputs[i][0]) if visible else [({6: 4, 7: 3, 16: 3}).get(i, -2), 0]
                    answer = letters[max(range(2), key=logits.__getitem__)]
                else:
                    answer, logits = outputs[i][j] if visible else ("C", [0, 0, 4])
                panel.pred[arm][qid] = dict(
                    question_id=qid, route=arm, field=field, group_id=group, view_id=view,
                    support_view_ids=["ref-a"], target=target, option_order=list(options), prompt_sha256=e.sha(qid),
                    logits=logits, option_token_ids=list(range(len(options))),
                    first_id=letters.index(answer) if answer in letters else 99, pred=answer,
                    kq=16, kr=[16], kextra=0, generated=1, layout_id=layout_id, spans=[[1, 17], [19, 35]],
                    length=50, positions=e.sha("positions"), input_sha256=e.sha("input"),
                )
    return panel, masks


class UtilizationTest(unittest.TestCase):
    def setUp(self):
        self.panel, self.masks = fixture()
        self.mask_lock = patch("utilization.diagnostics._locked_masks", return_value=(self.masks, "mask-hash"))
        self.open_masks = self.mask_lock.start()
        self.addCleanup(self.mask_lock.stop)

    def report(self, allow_position_change=False):
        return summarize(self.panel, [Pair("base", "other", allow_position_change)], "mock-mask-path")

    def test_paired_state_and_threshold_counts(self):
        data = self.report()
        all_visible, hit, miss = data["pairs"]
        self.assertEqual([r["n_visible"] for r in (all_visible, hit, miss)], [6, 4, 2])
        self.assertEqual([r["rescued"] for r in (all_visible, hit, miss)], [2, 2, 0])
        self.assertEqual([r["lost"] for r in (all_visible, hit, miss)], [2, 1, 1])
        for key, expected in {
            "rescued_100": 1, "rescued_011": 1, "lost_100": 1, "lost_011": 1,
            "rescue_denominator": 4, "loss_denominator": 2,
            "type_negative_to_correct": 1, "type_invalid_to_correct": 1,
            "type_correct_to_specific_wrong": 1, "loc_specific_wrong_to_correct": 1,
            "loc_negative_to_correct": 0, "loc_correct_to_negative": 1,
        }.items():
            self.assertEqual(all_visible[key], expected, key)
        base = data["arms"][0]
        self.assertEqual([base[f"correct_{bits}"] for bits in ("011", "100", "111")], [1, 3, 2])
        self.assertEqual((base["both_without_none_correct"], base["alarm_without_none_any_wrong"],
                          base["no_alarm_without_none_both_correct"]), (4, 2, 1))
        alarms = data["alarms"][0]
        self.assertEqual(alarms["threshold_visible_joint"], 1)
        self.assertEqual((alarms["normal_fpr"], alarms["threshold_normal_fpr"]), (2, 1))
        self.assertEqual((alarms["invisible_fpr"], alarms["threshold_invisible_fpr"]), (1, 0))
        self.assertEqual(data["thresholds"]["base"]["value"], 3)
        self.assertEqual(data["threshold_source"], "fitted_dev1")

    def test_reject_changed_evidence_before_opening_masks(self):
        item = self.panel.layout["other"]["group-0"]
        for field, value in (("a_sha256", e.sha("different a")), ("raw", e.sha("different raw")),
                             ("score_sha", e.sha("different score")),
                             ("router_support_ids", ["ref-a", "changed"])):
            with self.subTest(field=field), patch.dict(item, {field: value}):
                with self.assertRaisesRegex(RuntimeError, "drift|supports differ"):
                    self.report()
        pred = self.panel.pred["other"]["group-0-vis"]
        with patch.dict(pred, {"prompt_sha256": e.sha("different prompt")}):
            with self.assertRaisesRegex(ValueError, "option or prompt drift"):
                self.report()
        self.open_masks.assert_not_called()

    def test_position_pair_still_requires_same_selection(self):
        arm = self.panel.layout["other"]
        for item in arm.values():
            item["grid_coords"] = [[value + 2 for value in axis] for axis in item["grid_coords"]]
        self.panel.specs["other"]["position"] = "shift"
        for pred in self.panel.pred["other"].values():
            pred["positions"] = e.sha("shifted")
        with self.assertRaisesRegex(RuntimeError, "grid coordinate drift"):
            self.report()
        self.assertEqual(self.report(True)["coordinate_changes"][0]["packed_changes_by_question"],
                         dict(vis=17, type=17, loc=17))
        item = arm["group-0"]
        item["idx"] = list(range(1, 17))
        item["grid_coords"] = [[2] * 16, [2 + i // 16 for i in item["idx"]],
                               [2 + i % 16 for i in item["idx"]]]
        with self.assertRaisesRegex(RuntimeError, "idx drift"):
            self.report(True)

    def test_dev2_requires_panel_thresholds_and_uses_them_without_refitting(self):
        data = self.report()
        self.panel.split = "dev2"
        self.open_masks.reset_mock()
        with self.assertRaisesRegex(RuntimeError, "missing locked dev1 threshold"):
            self.report()
        self.open_masks.assert_not_called()
        self.panel.thresholds = {n: dict(lock, value=9) for n, lock in data["thresholds"].items()}
        with patch("utilization.stats._threshold", side_effect=AssertionError("unexpected refit")):
            replay = self.report()
        self.assertEqual(replay["threshold_source"], "locked_dev1")
        self.assertEqual(replay["thresholds"], self.panel.thresholds)
        self.assertTrue(all(a["threshold_visible_joint"] == 0 for a in replay["alarms"]))
