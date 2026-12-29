"""Quadrant rule, label gaps, pair-shared menus and the reorder helper for the E002 pilot."""
from __future__ import annotations

import unittest

import numpy as np

from e002 import questions
from e002.config import hkey, load_pilot

PILOT = load_pilot()
PREFIX = PILOT["qa"]["prefix"]


def mask(*boxes):
    canvas = np.zeros((1024, 1024), dtype=bool)
    for y0, y1, x0, x1 in boxes:
        canvas[y0:y1, x0:x1] = True
    return canvas


def row(group="toy/NG/HS/S0001", code="HS", view_code=None, foreground=None, **extra):
    visible = code != "OK"
    name = f"{group}/toy__0001_{'NG_' + code if visible else 'OK'}_C1_20231023111538.jpg"
    count = int(np.count_nonzero(foreground)) if foreground is not None else 0
    return dict(
        view_id=name, group_id=group, object_defect_code=code, official_view_code=view_code or code,
        visibility="visible" if visible else "normal", mask_member=name if visible else None,
        mask_sha256="0" * 64 if visible else None, mask_pixels=count if visible else None,
        visibility_evidence="synthetic", defect_type=questions.DEFECT_LABELS.get(code, "").casefold(), **extra)


def item(view_id="toy/NG/HS/S0001/a.jpg", role="visible", code="HS"):
    return dict(view_id=view_id, product="toy", camera="C1", role=role, small_batch=False,
                defect_code=code, area_bin="tiny" if role == "visible" else "normal")


class QuadrantTests(unittest.TestCase):
    def test_unique_sixty_percent_winner(self):
        self.assertEqual(questions.quadrant(mask((100, 300, 50, 400)))[0], "upper-left")
        self.assertEqual(questions.quadrant(mask((600, 900, 520, 900)))[0], "lower-right")
        self.assertEqual(questions.quadrant(mask((100, 300, 50, 400), (100, 300, 520, 900)))[1], (70000, 76000, 0, 0))
        self.assertIsNone(questions.quadrant(mask((100, 300, 50, 440), (100, 300, 520, 900)))[0])
        self.assertIsNone(questions.quadrant(mask((100, 300, 50, 400), (100, 300, 520, 860)))[0])
        with self.assertRaises(ValueError):
            questions.quadrant(np.zeros((1024, 1024), dtype=bool))
        with self.assertRaises(ValueError):
            questions.quadrant(mask((100, 300, 50, 400)).astype(np.uint8))


class LabelTests(unittest.TestCase):
    @staticmethod
    def visible(boxes=((100, 300, 50, 400),), **extra):
        foreground = mask(*boxes)
        return row(foreground=foreground, **extra), foreground

    def test_normal_view(self):
        truth, gaps, counts, location = questions.labels(row(group="toy/OK/S0001", code="OK"), None)
        self.assertEqual(truth, {"binary": "No", "type": questions.NONE, "location": questions.NONE})
        self.assertEqual((gaps, counts, location), ({}, {}, None))
        with self.assertRaises(ValueError):
            questions.labels(row(group="toy/OK/S0001", code="OK"), mask((0, 9, 0, 9)))

    def test_visible_view_with_consistent_code(self):
        record, foreground = self.visible()
        truth, gaps, counts, location = questions.labels(record, foreground)
        self.assertEqual(truth, {"binary": "Yes", "type": "HS", "location": "upper-left"})
        self.assertEqual((gaps, location, sum(counts.values())), ({}, "upper-left", 70000))

    def test_type_gaps_name_their_reason(self):
        record, foreground = self.visible()
        self.assertEqual(questions.labels(dict(record, **{"filename_code": "QS"}), foreground)[1],
                         {"type": "filename-code-conflict"})
        self.assertEqual(questions.labels(dict(record, defect_type="pit"), foreground)[1],
                         {"type": "defect-type-name-mismatch"})
        self.assertEqual(questions.labels(record, foreground, conflicting_group=True)[1],
                         {"type": "filename-code-or-multiple-codes-in-group"})
        self.assertEqual(questions.labels(dict(record, official_view_code="AK"), foreground)[1],
                         {"type": "view-code-differs-from-object-code"})
        self.assertEqual(questions.labels(dict(record, filename_code="HS"), foreground)[0]["type"], "HS")

    def test_location_needs_a_unique_quadrant(self):
        record, foreground = self.visible(((100, 300, 50, 440), (100, 300, 520, 900)))
        truth, gaps, counts, location = questions.labels(record, foreground)
        self.assertEqual((truth["binary"], truth["type"], location), ("Yes", "HS", None))
        self.assertEqual(gaps, {"location": "no-unique-quadrant-with-60-percent"})

    def test_mask_pixel_count_must_match_the_audit(self):
        record, foreground = self.visible(((0, 10, 0, 10),))
        with self.assertRaises(ValueError):
            questions.labels(dict(record, mask_pixels=99), foreground)

    def test_code_conflicts_scan_every_view_of_a_group(self):
        rows = [row(group="toy/NG/HS/S0001"), row(group="toy/NG/HS/S0002", filename_code="QS"),
                row(group="toy/NG/HS/S0003"), row(group="toy/NG/HS/S0003", view_code="AK"),
                row(group="toy/OK/S0004", code="OK"), row(group="toy/NG/HS/S0005", view_code="OK")]
        self.assertEqual(questions.code_conflicts(rows), {"toy/NG/HS/S0002", "toy/NG/HS/S0003"})


class MenuTests(unittest.TestCase):
    def test_menu_order_comes_from_the_pair_hash_and_covers_every_option(self):
        for kind in ("type", "location"):
            menu = questions.menu_for("ab12", kind, 42)
            order = sorted(questions.OPTIONS[kind], key=lambda value: hkey(42, "e002-menu", ["ab12", kind, value]))
            self.assertEqual(list(menu), [chr(65 + index) for index in range(len(order))])
            self.assertEqual(list(menu.values()), order)
            self.assertEqual(questions.menu_for("ab12", kind, 42), menu)
            self.assertNotEqual(questions.menu_for("ab12", kind, 42), questions.menu_for("cd34", kind, 42))
        self.assertEqual(questions.menu_for("ab12", "binary", 42), {})

    def test_question_fields(self):
        pair = "ab12"
        good, bad = item("toy/OK/S0001/a.jpg", "normal", "OK"), item()
        menus = {kind: questions.menu_for(pair, kind, 42) for kind in questions.KINDS}
        first = questions.make_question(bad, pair, "binary", {"binary": "Yes"}, {}, PILOT)
        self.assertEqual(first["prompt"], f"{PREFIX}\n{questions.BINARY_PROMPT}")
        self.assertEqual((first["options"], first["truth_letter"], first["max_new_tokens"]), ({}, "Yes", 32))
        self.assertEqual((first["question_id"], first["role"], first["defect_code"], first["area_bin"]),
                         ("toy/NG/HS/S0001/a.jpg::binary", "visible", "HS", "tiny"))
        truth = {"type": "HS", "location": "upper-left"}
        ask = questions.make_question(bad, pair, "type", truth, menus["type"], PILOT)
        self.assertEqual(ask["prompt"], f"{PREFIX}\n" + "\n".join(
            [questions.STEMS["type"], *[f"{letter}. {questions.OPTIONS['type'][value]}"
                                        for letter, value in menus["type"].items()], questions.LETTER_INSTRUCTION]))
        self.assertEqual((ask["truth_letter"], ask["max_new_tokens"], ask["stem"]),
                         (questions.letter(menus["type"], "HS"), 8, questions.STEMS["type"]))
        none = questions.make_question(good, pair, "location", {"location": questions.NONE}, menus["location"], PILOT)
        self.assertEqual(none["menu"], menus["location"])
        self.assertEqual(none["truth_letter"], questions.letter(menus["location"], questions.NONE))
        self.assertEqual((none["role"], none["area_bin"], none["defect_code"]), ("normal", "normal", "OK"))

    def test_shift_moves_every_option_left_and_wraps(self):
        for kind in ("type", "location"):
            menu = questions.menu_for("ab12", kind, 42)
            letters = sorted(menu)
            moved = questions.shift_menu(menu)
            self.assertEqual([moved[letter] for letter in letters], [menu[letters[(i + 1) % len(letters)]] for i in range(len(letters))])
            again, times = dict(menu), 0
            while again != menu or not times:
                again = questions.shift_menu(again)
                times += 1
            self.assertEqual(times, len(menu))
        self.assertEqual(questions.shift_menu({"A": "x", "B": "y", "C": "z"}), {"A": "y", "B": "z", "C": "x"})

    def test_reordered_keeps_the_truth_and_remaps_the_letter(self):
        pair = "ab12"
        ask = questions.make_question(item(), pair, "location", {"location": "upper-left"},
                                      questions.menu_for(pair, "location", 42), PILOT)
        other = questions.reordered(ask)
        self.assertNotIn("variant", ask)
        self.assertEqual(other["truth_semantic"], "upper-left")
        self.assertEqual(other["truth_letter"], questions.letter(other["menu"], "upper-left"))
        self.assertNotEqual(other["truth_letter"], ask["truth_letter"])
        self.assertEqual(other["menu"], questions.shift_menu(ask["menu"]))
        self.assertEqual(other["options"][other["truth_letter"]], "Upper left")
        self.assertEqual(other["prompt"], f"{PREFIX}\n" + "\n".join(
            [questions.STEMS["location"], *[f"{letter}. {text}" for letter, text in other["options"].items()],
             questions.LETTER_INSTRUCTION]))
        self.assertEqual((other["parent"], other["question_id"]), (ask["question_id"], ask["question_id"] + "::reordered"))
        self.assertEqual(ask["prompt"], questions.make_question(item(), pair, "location", {"location": "upper-left"},
                                                                questions.menu_for(pair, "location", 42), PILOT)["prompt"])


if __name__ == "__main__":
    unittest.main()
