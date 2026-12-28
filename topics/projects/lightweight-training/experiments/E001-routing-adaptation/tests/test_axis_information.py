"""DScale7b. Check information accounting with exact synthetic laws and locked train data."""
from copy import deepcopy
from itertools import product
from math import log
import os
from pathlib import Path
import unittest

from lt import axis_information as info, axis_questions as aq
from lt.data_build import LOC, NEG, NONE, TYPES, render


def row(i, code, loc):
    visible = loc != NONE
    r = dict(view_id=str(i), role="train", support_role="train", loc=loc, code=code, questions={},
             mask_pixels=int(visible), visibility="visible" if visible else "normal",
             quadrant_counts=[int(x == loc) for x in LOC] if visible else [])
    for kind, menu, truth in (("vis", dict(Yes="Yes", No="No"), "Yes" if visible else "No"),
                              ("type", TYPES | NEG, code), ("loc", LOC | NEG, loc)):
        render(r, kind, menu, list(menu), truth)
    return r


def observed(arm, pairs):
    design = aq.design(24, 24)
    plan = {p["vis"][0]: p for p in design}
    result = []
    for i, (s, pair) in enumerate(product(aq.AXES, pairs)):
        source = row(i, *pair)
        actual = source if arm == "replay" else aq.transform_one(source, plan[s], arm)
        result.append(info.decode(source, actual, s, arm))
    return result


class Information(unittest.TestCase):
    def test_fair_axes_and_shared_visibility(self):
        pairs = [("PS", q) for q in LOC] + [(NONE, NONE)] * 4
        for arm in info.LOCKS:
            stat = info.summarize(observed(arm, pairs), arm)
            bits = stat["bits"]
            self.assertEqual(bits["original"], 2)
            self.assertEqual(bits["extra"], 0)
            self.assertEqual(bits["repeated_visibility"], 2)
            self.assertEqual(bits["lost"], 0.5 if arm == "coarse_last" else 0)
            self.assertEqual(bits["redundancy"], 2.5 if arm == "coarse_first" else 2)
            self.assertEqual(stat["strict_unique"], 8 if arm == "coarse_last" else 16)
            self.assertEqual(bits["private"][0], 0.5 if arm == "factored" else 0)

    def test_type_can_hide_missing_axis_in_a_finite_sample(self):
        labels = observed("coarse_last", [("PS", "upper-left"), ("AK", "lower-left")])
        last_lr = [r for r in labels if r["s"] == "upper_lower"]
        stat = info.summarize(last_lr, "coarse_last")
        self.assertEqual(stat["bits"]["lost_without_type"], 1)
        self.assertEqual(stat["bits"]["lost"], 0)
        self.assertEqual(stat["sample_unique"], 2)
        self.assertEqual(stat["strict_unique"], 0)

    def test_order_has_no_label_credit(self):
        labels = observed("factored", [("PS", "upper-left")])
        self.assertEqual(info.entropy(labels, "ab", ""), 1)
        self.assertEqual(info.summarize(labels, "factored")["bits"]["joint"], 0)
        self.assertAlmostEqual(info.entropy(labels + labels[:1], "s", ""), log(3, 2)-2/3)

    def test_uniform_alarm_and_conditional_detail(self):
        reword, split = (info.uniform_ce(k) for k in [(2, 9, 5), (3, 9, 3)])
        for x in (reword, split):
            self.assertAlmostEqual(x["detail_given_visible_nats"], log(32)/3)
        self.assertAlmostEqual(split["visibility_nats"]-reword["visibility_nats"], log(9/10)/3)

    def test_menu_change_and_wrong_label(self):
        source = row(1, "PS", "upper-left")
        plan = aq.design(24, 24)[0]
        s = plan["vis"][0]
        changed = aq.transform_one(source, plan, "factored")
        label = info.decode(source, changed, s, "factored")
        shifted = {f: (axis, menu[1:]+menu[:1]) for f, (axis, menu) in plan.items()}
        other = aq.transform_one(source, shifted, "factored")
        self.assertNotEqual(changed["questions"]["vis"]["target"], other["questions"]["vis"]["target"])
        self.assertEqual(info.decode(source, other, s, "factored"), label)
        for change in ("target", "semantic", "id"):
            bad = deepcopy(changed)
            q = bad["questions"]["vis"]
            if change == "id":
                q["question_id"] = source["questions"]["vis"]["question_id"]
            else:
                q["target"] = (q["target"] + 1) % 3
                if change == "semantic":
                    q["answer"] = q["letters"][q["target"]]
                    q["semantic_answer"] = q["option_ids"][q["answer"]]
            with self.assertRaises(ValueError):
                info.decode(source, bad, s, "factored")


@unittest.skipUnless(os.environ.get("DSCALE7_CHECK_TRAIN") == "1", "requires locked train files")
class LockedTrain(unittest.TestCase):
    def test_both_horizons(self):
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "")
        arms = info.audit(Path(os.environ["LT_ROOT"]))["arms"]
        for step, n in (("576", 1536), ("672", 2304)):
            base = arms["replay"]["horizons"][step]
            for arm, result in arms.items():
                summary = result["horizons"][step]
                self.assertEqual(summary["order_type_quadrant"], base["order_type_quadrant"])
                self.assertEqual(summary["new_ids"], n*dict(replay=0, coarse_first=1, coarse_last=1,
                                                            factored=2, reword=2)[arm])
                self.assertEqual(summary["new_image_tasks"], 0 if arm == "reword" else summary["new_ids"])
                for subset in ("all", "visible"):
                    stat = summary[subset]["pooled"]
                    self.assertEqual(stat["n"], n if subset == "all" else n//2)
                    self.assertEqual(stat["bits"]["extra"], 0)
                    self.assertEqual(stat["bits"]["lost"] == 0, arm != "coarse_last")
                    for metric in ("joint", "lost", "redundancy"):
                        groups = [summary[subset][s] for s in aq.AXES]
                        self.assertAlmostEqual(stat["bits"][metric], sum(
                            g["n"] * g["bits"][metric] for g in groups) / stat["n"])
            self.assertEqual(base["all"], arms["reword"]["horizons"][step]["all"])
            self.assertAlmostEqual(arms["factored"]["mean_uniform_nats"] -
                                   arms["reword"]["mean_uniform_nats"], log(9/10)/3)
