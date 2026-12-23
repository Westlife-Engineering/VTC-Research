from collections import Counter
import unittest

import numpy as np

from diagnostics.cohort import _letter_counts
from diagnostics.questions import NONE, labels, make_controls, make_questions, model_request, quadrant


class AutomaticQuestionTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((8, 8), dtype=bool)
        self.mask[0, :3] = True
        self.mask[4, :2] = True
        self.visible = dict(visibility="visible", official_view_code="HS", object_defect_code="HS",
                            visibility_evidence="official-view-and-mask", mask_member="mask.png",
                            mask_sha256="verified-mask-hash", mask_pixels=5, defect_type="scratch")

    def test_location_uses_exact_sixty_percent_and_reports_exclusion(self):
        self.assertEqual(quadrant(self.mask), ("upper-left", (3, 0, 2, 0)))
        tied = self.mask.copy()
        tied[4, 2] = True
        self.assertEqual(quadrant(tied), (None, (3, 0, 3, 0)))
        tied[0, 4] = True
        truth, gaps, counts = labels(dict(self.visible, mask_pixels=7), tied)
        self.assertEqual(truth, {"binary": "Yes", "type": "HS"})
        self.assertEqual(gaps, {"location": "no-unique-quadrant-with-60-percent"})
        self.assertEqual(sum(counts.values()), 7)
        with self.assertRaises(ValueError):
            labels(self.visible, tied)

    def test_conflicting_type_keeps_binary_and_location(self):
        conflict = dict(self.visible, object_defect_code="QS", filename_code="HS")
        truth, gaps, _ = labels(conflict, self.mask)
        self.assertEqual(truth, {"binary": "Yes", "location": "upper-left"})
        self.assertEqual(gaps, {"type": "unresolved-defect-code"})
        self.assertEqual(labels(self.visible, self.mask, conflicting_group=True)[:2], (truth, gaps))

    def test_true_normal_and_verified_invisible_are_negative_only_in_their_view(self):
        normal = dict(visibility="normal", official_view_code="OK", object_defect_code="OK",
                      visibility_evidence="official-normal", mask_member=None, mask_sha256=None)
        invisible = dict(normal, visibility="invisible", object_defect_code="HS")
        expected = {"binary": "No", "type": NONE, "location": NONE}
        self.assertEqual(labels(normal, None)[0], expected)
        self.assertEqual(labels(invisible, None)[0], expected)
        with self.assertRaises(ValueError):
            labels(invisible, self.mask)
        with self.assertRaises(ValueError):
            labels(dict(invisible, visibility="excluded"), None)

    def test_balancing_stability_and_private_control_joins(self):
        truth, mates, paths = {}, {}, {}
        for i in range(11):
            positive, negative = f"part/NG/{i}", f"part/OK/{i}"
            truth[positive] = {"binary": "Yes", "type": "HS", "location": "upper-left"}
            truth[negative] = {"binary": "No", "type": NONE, "location": NONE}
            mates.update({positive: negative, negative: positive})
            paths.update({positive: f"native/{i}p.jpg", negative: f"native/{i}n.jpg"})
        quick = set(list(truth)[:8])
        questions = make_questions(truth, quick, seed=42)
        self.assertEqual(questions, make_questions(dict(reversed(list(truth.items()))), quick, seed=42))
        distributions = _letter_counts(questions, quick)
        self.assertEqual(sorted(distributions["quick"]["location"].values()), [1, 1, 2, 2, 2])
        for cohort in distributions.values():
            for counts in cohort.values():
                self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)
        controls, gaps = make_controls(questions, mates, paths, seed=42)
        self.assertFalse(gaps)
        by_id = {q["question_id"]: q for q in questions}
        by_view_kind = {(q["view_id"], q["kind"]): q for q in questions}
        for control in controls:
            source = by_id[control["question_id"]]
            request = model_request(control, control["native_image"])
            self.assertEqual(set(request), {"question_id", "kind", "variant", "prompt", "native_image"})
            self.assertNotIn(source["view_id"], request["prompt"])
            if control["variant"] == "text-only":
                self.assertIsNone(request["native_image"])
                self.assertEqual(request["prompt"], source["prompt"])
            elif control["variant"] == "swapped-image":
                self.assertEqual(request["prompt"], source["prompt"])
                peer = by_view_kind[control["input_view_id"], control["kind"]]
                self.assertNotEqual(peer["semantic_answer"], source["semantic_answer"])
                if control["kind"] != "binary":
                    self.assertEqual(source["option_ids"][control["answer"]], peer["semantic_answer"])
            else:
                self.assertNotEqual(request["prompt"], source["prompt"])
                self.assertNotEqual(control["answer"], source["answer"])
                self.assertEqual(Counter(control["option_ids"].values()), Counter(source["option_ids"].values()))
