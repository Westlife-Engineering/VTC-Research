"""Forced ranking is an offline readout. It does not relax the strict generation rule."""
from itertools import permutations, product
from unittest import TestCase

import numpy as np

from choice_release import edited_paths, row_count
from diagnostics import choice_scores as sc
from diagnostics.questions import NONE, OPTIONS


def sample(values, prediction="A", answer="C", null="B"):
    labels = tuple("ABCDE")
    ids = {}
    order = iter(k for k in OPTIONS["location"] if k != NONE)
    for letter in labels:
        ids[letter] = NONE if letter == null else next(order)
    gold = dict(answer=answer, kind="location", semantic_answer=ids[answer], option_ids=ids,
                options={k: OPTIONS["location"][v] for k, v in ids.items()})
    response = dict(nt=2, raw_response=prediction, option_ids=list(range(32, 37)), option_logits=list(values))
    return response, labels, gold, ("normal" if null == answer else "visible")


class ChoiceTests(TestCase):
    def test_all_tie_and_null_first(self):
        for values in ([0, 1, 0, 0, 0], [0]*5):
            a = sc.score(*sample(values, "B"))
            self.assertEqual(a.state, "none")
            self.assertEqual(a.values["true_top"], .25)
            self.assertEqual(a.values["unique_true_top"], 0)
            self.assertEqual(a.values["includes_true_top"], 1)
            self.assertEqual(a.values["true_minus_competitor"], 0)
            self.assertEqual(a.values["true_minus_none"], -values[1])

    def test_rank_is_independent_of_text(self):
        for raw, state in ((" C ", "correct_specific"), ("B", "none"), ("A", "wrong_specific"),
                           ("D.", "invalid"), ("no", "invalid")):
            got = sc.score(*sample([1, 3, 2, 0, 0], raw))
            self.assertEqual(got.state, state)
            self.assertEqual(got.values["correct"], int(raw.strip() == "C"))
            self.assertEqual(got.values["true_top"], 1)
            self.assertEqual(got.values["specific_minus_none"], -1)

    def test_all_positions_are_semantic(self):
        for a, b in permutations("ABCDE", 2):
            for values in product((0., 1.), repeat=5):
                r = sc.score(*sample(values, a, a, b))
                keep = {label: v for label, v in zip("ABCDE", values) if label != b}
                winners = [k for k in keep if keep[k] == max(keep.values())]
                self.assertEqual(r.values["true_top"], (a in winners)/len(winners))
                self.assertEqual(r.values["correct"], 1)

    def test_never_infer_specific_answer_on_normal(self):
        a = sc.score(*sample([4, 1, 0, 0, 0], "B", answer="B"))
        b = sc.score(*sample([4, 1, 0, 0, 0], "A", answer="B"))
        stats, matrix = sc.summarize({"case": ("A", [(a, b)])}, False, 1)
        self.assertNotIn("true_top", stats)
        self.assertEqual(stats["delta_correct"], -1)
        self.assertEqual(matrix["none_to_wrong_specific"], 1)
        self.assertEqual(stats["lost"], 1)

    def test_average_seeds_then_pieces(self):
        a = sc.score(*sample([0, 1, 0, 0, 0], "B"))
        b = sc.score(*sample([0, 1, 2, 0, 0], "C"))
        c = sc.score(*sample([1, 0, 0, 0, 0], "A"))
        data = {"1": ("class A", [(a, b), (c, b), (b, a)]), "2": ("class B", [(a, a)]*3)}
        stats, matrix = sc.summarize(data, True, 3)
        self.assertEqual(stats["n"], 2)
        self.assertAlmostEqual(stats["delta_correct"], 1/6)
        self.assertAlmostEqual(stats["delta_correct_lo"], 1/6)
        self.assertAlmostEqual(stats["delta_correct_hi"], 1/6)
        self.assertAlmostEqual(matrix["none_to_correct_specific"], 1/3)
        self.assertAlmostEqual(stats["gained"], 2/3)
        self.assertAlmostEqual(sum(matrix.values()), 2)
        with self.assertRaises(ValueError):
            sc.summarize(data, True, 1)
        self.assertEqual(sc.summarize({}, True, 3), (dict(n=0, categories=0), {}))

    def test_integrity(self):
        for bad in ("menu", "answer", "order", "side", "nonfinite"):
            row = list(sample([0]*5))
            if bad == "menu":
                row[2]["option_ids"]["A"] = NONE
            if bad == "answer":
                row[2]["answer"] = "A"
            if bad == "order":
                row[0]["option_ids"].reverse()
            if bad == "side":
                row[3] = "normal"
            if bad == "nonfinite":
                row[0]["option_logits"][2] = np.nan
            with self.assertRaises(ValueError):
                sc.score(*row)

    def test_edits_require_all_seeds(self):
        starts, trace = [], []
        for s, d in product(("uniform", "visionselector", "s0"), (3, 8)):
            starts.append(dict(selector=s, divisor=d, path_id="original"))
            for seed, name in product((42, 43, 44), ("defect-remove", "defect-add")):
                missing = s == "s0" and seed == 43 and name == "defect-remove" and d == 3
                trace.append(dict(selector=s, divisor=d, name=name, seed=seed, original_path_id="original",
                                  full_path_id="full", reason="none left" if missing else None,
                                  arms=[] if missing else [{"name": x, "path_id": x} for x in ("ordinary", "target")]))
        plan = dict(starts=starts, trace=trace)
        visible = list(edited_paths(plan, "visible"))
        self.assertEqual(len(visible), 18)
        self.assertEqual([r[:2] for r in visible if not r[-1]], [("s0-3", "defect-remove")])
        self.assertEqual(len(list(edited_paths(plan, "normal"))), 6)
        self.assertEqual([row_count(a) for a in ("full", "vs-8", "AP192-3", "resize-0.67")], [576, 72, 192, 256])
        trace.append(trace[0])
        with self.assertRaises(ValueError):
            list(edited_paths(plan, "visible"))
