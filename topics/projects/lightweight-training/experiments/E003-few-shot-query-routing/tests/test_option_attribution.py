"""Synthetic option-rotation attribution and receipt guards."""
from copy import deepcopy
from itertools import product
from pathlib import Path
import unittest
from unittest.mock import patch

from lt.data_build import render

import engine as e
import option_attribution as oa
from test_utilization import fixture


def panels():
    original, _ = fixture()
    rotated = deepcopy(original)
    rotated.reorder = True
    for before, after in zip(original.rows, rotated.rows, strict=True):
        before.update(role="design", category="synthetic")
        after.update(role="design", category="synthetic")
        for field, prior in list(before["questions"].items()):
            menu = {meaning: meaning for meaning in prior["option_ids"].values()}
            render(before, field, menu, list(menu), prior["semantic_answer"])
        after["questions"] = deepcopy(before["questions"])
        oa.rotate_options(after)
        for name in original.specs:
            gid = before["group_id"]
            for panel in (original, rotated):
                panel.layout[name][gid].update(adapted=e.sha("adapted"), final=e.sha("final"))
            for field in oa.FIELDS:
                previous_id = f"{gid}-{field}"
                q, r = before["questions"][field], after["questions"][field]
                base = original.pred[name].pop(previous_id)
                new = rotated.pred[name].pop(previous_id)
                for question, pred, panel in ((q, base, original), (r, new, rotated)):
                    pred.update(question_id=question["question_id"], target=question["target"],
                                option_order=list(question["option_ids"].values()),
                                prompt_sha256=e.sha(question["prompt"]))
                    panel.pred[name][question["question_id"]] = pred
                by_meaning = dict(zip(q["option_ids"].values(), base["logits"], strict=True))
                new["logits"] = [by_meaning[semantic] for semantic in r["option_ids"].values()]
                if base["pred"] in q["letters"]:
                    selected = q["option_ids"][base["pred"]]
                    new["pred"] = next(letter for letter in r["letters"] if r["option_ids"][letter] == selected)
                    new["first_id"] = r["letters"].index(new["pred"])
    return original, rotated


def predict(panel, arm, row, field, semantic, logits):
    question = row["questions"][field]
    prediction = panel.pred[arm][question["question_id"]]
    order = prediction["option_order"]
    prediction["logits"] = [logits[meaning] for meaning in order]
    prediction["first_id"] = order.index(semantic) if semantic is not None else 99
    prediction["pred"] = question["letters"][prediction["first_id"]] if semantic is not None else "?"


class OptionAttributionTest(unittest.TestCase):
    def test_all_boolean_patterns_and_reversibility(self):
        for left, right in product(oa.COMBINATIONS, repeat=2):
            values, sixths = oa.decompose(left, right)
            reversed_values, reversed_sixths = oa.decompose(right, left)
            self.assertEqual(values, reversed_values[::-1])
            self.assertEqual(sixths, tuple(-a for a in reversed_sixths))
            self.assertEqual(values[0], int(all(left)))
            self.assertEqual(values[-1], int(all(right)))
            self.assertEqual(sum(sixths), 6 * (values[-1] - values[0]))
            for j in range(len(oa.FIELDS)):
                if left[j] == right[j]:
                    self.assertEqual(sixths[j], 0)
        self.assertEqual(oa.decompose((0, 0, 0), (1, 1, 1))[1], (2, 2, 2))
        self.assertEqual(oa.decompose((0, 1, 1), (1, 0, 1))[1], (3, -3, 0))

    def test_pair_interaction_and_fixed_visible_scopes(self):
        original, rotated = panels()
        loc = {"correct": 4.0, "wrong": 1.0, oa.NONE: 4.125}
        predict(rotated, "other", rotated.rows[0], "loc", oa.NONE, loc)
        results = oa.analyze(original, rotated, [("base", "other")])
        arm_rows = results["tables"]["arm-attribution.csv"]
        answer_rows = results["tables"]["answer-changes.csv"]
        location_rows = results["tables"]["location-transitions.csv"]
        pair_rows = results["tables"]["pair-attribution.csv"]
        arm = next(r for r in arm_rows if r["arm"] == "other" and r["scope"] == oa.VISIBLE)
        self.assertEqual((arm["n"], arm["joint_000"], arm["joint_111"], arm["loc_shapley_sixths"]), (6, 2, 1, -6))
        pair = next(r for r in pair_rows if r["scope"] == oa.VISIBLE)
        self.assertEqual((pair["joint_change"], pair["loc_shapley_sixths"]), (-1, -6))
        self.assertLess(pair_rows[1]["n"], pair_rows[0]["n"])
        loc_answer = next(r for r in answer_rows if r["arm"] == "other" and r["scope"] == oa.VISIBLE and r["field"] == "loc")
        self.assertEqual((loc_answer["lost"], loc_answer["near_lost"], loc_answer["entered_no_defect"]), (1, 1, 1))
        self.assertEqual(loc_answer["original_without_none_correct"], loc_answer["rotated_without_none_correct"])
        evidence = next(r for r in location_rows if r["arm"] == "other" and r["scope"] == oa.ORIGINAL_SCREEN
                        and r["original_loc"] == "correct" and r["rotated_loc"] == "no_defect")
        self.assertEqual((evidence["count"], evidence["near_either"], evidence["rotated_without_none_correct"]), (1, 1, 1))

    def test_reject_drift_in_ids_options_and_packing(self):
        original, rotated = panels()
        oa.verify_inputs(original, rotated)
        with patch.dict(rotated.rows[0], {"group_id": "bad"}):
            with self.assertRaisesRegex(ValueError, "wrong group_id"):
                oa.verify_inputs(original, rotated)
        qid = rotated.rows[0]["questions"]["vis"]["question_id"]
        with patch.dict(rotated.pred["base"][qid], {"positions": e.sha("changed")}):
            with self.assertRaisesRegex(RuntimeError, "coordinates"):
                oa.verify_inputs(original, rotated)
        with patch.dict(rotated.layout["base"]["group-0"], {"raw": e.sha("changed")}):
            with self.assertRaisesRegex(RuntimeError, "visual layout"):
                oa.verify_inputs(original, rotated)
        with patch.dict(rotated.rows[0]["questions"]["vis"], {"options": {"A": "bad", "B": "bad"}}):
            with self.assertRaisesRegex(RuntimeError, "permutation"):
                oa.verify_inputs(original, rotated)

    def test_reject_wrong_receipt_scope_before_collecting(self):
        with patch("option_attribution.e.read", return_value={"split": "dev2"}):
            with patch("option_attribution.quality.collect") as collect:
                with self.assertRaisesRegex(RuntimeError, "dev1 panel"):
                    oa._source_groups(Path("not-opened"), {"x"})
                collect.assert_not_called()


if __name__ == "__main__":
    unittest.main()
