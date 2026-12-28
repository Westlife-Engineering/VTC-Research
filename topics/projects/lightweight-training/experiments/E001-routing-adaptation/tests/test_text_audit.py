"""Synthetic menus only. No model or external manifest needed."""
from copy import deepcopy
from string import ascii_uppercase
import unittest

from lt.text_audit import (NONE, DRAWS, Model, Sample, axes, compare_order, diagnostics, evaluate,
                           matched, parse, permutations, structure)

MENU = ("Pit in the upper left", "Abrasion in the upper left", NONE,
        "Pit in the lower right", "Abrasion in the lower right")


def prompt(stem):
    return "\n".join([stem, *(f"{k}. {v}" for k, v in zip(ascii_uppercase, MENU)),
                      "Answer with one option letter only."])


class TextTests(unittest.TestCase):
    def test_only_options_survive(self):
        self.assertEqual(parse(prompt("unseen wording"), "binding")[1],
                         parse(prompt("train wording"), "binding")[1])
        with self.assertRaises(AssertionError):
            parse(prompt("bad").replace("B. ", "C. "), "binding")
        with self.assertRaises(AssertionError):
            parse(prompt("bad") + "\nanswer", "binding")

    def test_grid_is_anonymous_and_not_order_free(self):
        renamed = tuple(v.replace("Pit", "Damage").replace("upper left", "upper right") for v in MENU)
        self.assertEqual(structure(MENU, "binding"), structure(renamed, "binding"))
        # Full reversal here renames both axes, preserving this particular anonymous pattern.
        self.assertEqual(structure(MENU, "binding"), structure(MENU[::-1], "binding"))
        changed = MENU[:3] + MENU[3:][::-1]
        self.assertNotEqual(structure(MENU, "binding"), structure(changed, "binding"))
        with self.assertRaises(AssertionError):
            axes(MENU[:-1] + ("Damage in the lower right",))

    def test_pair_bound_and_bad_match(self):
        a = Sample(MENU, MENU[0], "visible")
        b = Sample(MENU, NONE, "normal")
        c = Sample(MENU, MENU[1], "visible")
        self.assertTrue(matched([a, b, c, b], NONE))
        self.assertFalse(matched([a, c, b], NONE))
        info = diagnostics("binding", [a, b, c, b], [])
        self.assertEqual((info["full_prompt_ceiling"], info["pair_both_ceiling"]), (2, 0))
        results = []
        model = Model("binding", [(MENU, MENU[0]), (MENU, NONE)])
        evaluate("dev1", "binding", [a, b, c, b], model, results)
        self.assertTrue(all(r["total"] <= 2 and r["rotated"] <= 2 for r in results))

    def test_semantic_letter_changes(self):
        a = Sample(MENU, MENU[0], "visible")
        moved = {MENU: MENU[1:]+MENU[:1]}
        self.assertEqual(compare_order([a], [MENU[0]], [MENU[0]], moved),
                         dict(same_sem=1, same_letter=0, gain=0, loss=0))
        self.assertEqual(compare_order([a], [MENU[0]], [MENU[1]], moved),
                         dict(same_sem=0, same_letter=1, gain=0, loss=1))
        draws = list(permutations([MENU], "binding"))
        self.assertEqual(draws, list(permutations([MENU], "binding")))
        self.assertEqual(len(draws), DRAWS + 1)
        self.assertEqual(draws[0][MENU], MENU[2:] + MENU[:2])

    def test_prediction_does_not_update_training_counts(self):
        obs = [(MENU, NONE)]*9 + [(MENU, MENU[0])]*4 + [(MENU, MENU[1])]
        model = Model("binding", obs, True)
        original = deepcopy(vars(model))
        for m in permutations([MENU], "binding"):
            results = model.predict(m[MENU])
            self.assertNotIn(NONE, results.values())
            self.assertEqual(results["factor"], MENU[0])
            self.assertEqual(results["semantic"], MENU[0])
        self.assertEqual(vars(model), original)
        self.assertEqual(model.predict(MENU), Model("binding", obs[::-1], True).predict(MENU))

    def test_detection_is_distinct_from_multiclass_accuracy(self):
        m = ("Lower right", "Upper right", "Lower left", "Upper left", NONE)
        model = Model("loc", [(m, NONE)]*2 + [(m, v) for v in m[:3]])
        result = model.predict(m)
        self.assertEqual(result["slot"], NONE)
        self.assertNotEqual(result["gate"], NONE)


if __name__ == "__main__":
    unittest.main()
