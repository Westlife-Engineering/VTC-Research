import unittest
from types import SimpleNamespace

import numpy as np

from diagnostics import epoch_effects as e
from diagnostics.effects_reads import Reading

A = ("pointwise", 20, 8)
B = ("pointwise", 140, 8)


def view(index, visible=True, unstable=False):
    choices = {}
    keep = {arm: frozenset(range(576 // arm[-1])) for arm in e.ARMS}
    keep[B] = frozenset(range(1, 73))
    for kind in ("type", "location", "binary"):
        binary = kind == "binary"
        results = {}
        for arm in e.ARMS:
            new = (arm == B)
            changed = (new != (index == 1))
            if binary:
                letter = "Yes" if changed else "No"
                selected = (None, letter, letter, letter)
            else:
                letter = "A" if changed else "B"
                selected = (letter, letter, None, None)
            read = Reading((float(changed), float(changed)), selected, (0,), (int(changed),), letter)
            results[arm] = e.Answer(read, unstable and new, True, False)
        truth = ("Yes" if visible else "No") if binary else "A"
        choices[kind] = (truth, results)
    regions = SimpleNamespace(target={0, 11}, coverage=[.3 if i == 0 else .7 if i == 11 else 0 for i in range(576)])
    return e.Case(str(index), str(index), "apple", "visible" if visible else "normal",
                  visible, index != 2, regions if visible else None, keep, choices)


class EpochEffectsTest(unittest.TestCase):
    def test_frozen_pairs(self):
        self.assertEqual(len(e.ARMS), 25)
        self.assertEqual(len(set(e.contrasts())), 52)
        self.assertEqual({b[1] for role, a, b in e.contrasts() if role == "recall"}, {7, 9})

    def test_conditional_test(self):
        self.assertEqual(e.exact_sign(0, 0), 1)
        self.assertEqual(e.exact_sign(10, 0), 2/1024)
        self.assertEqual(e.exact_sign(1, 4), .375)
        self.assertEqual(e.exact_sign(4, 1), e.exact_sign(1, 4))
        items = [{"p": p} for p in (.2, .025, .04, .89)]
        e.holm(items)
        np.testing.assert_allclose([r["p_holm"] for r in items], [.4, .1, .12, .89])

    def test_normal_no_geometry_and_binary_rules(self):
        cases = [view(i, False) for i in range(3)]
        self.assertNotIn("recall", e.grid_row(cases, A, B))
        rows = list(e.task_rows(cases, "binary", A, B))
        strict, _, tau, _ = rows
        self.assertEqual(strict["invalid"], 3)
        self.assertEqual(strict["correct"], 0)
        self.assertEqual((tau["ref_events"], tau["events"], tau["correct"]), (1, 2, 1))
        self.assertEqual((tau["plus"], tau["minus"]), (2, 1))

    def test_paired_and_stability(self):
        records = [view(i, unstable=i == 2) for i in range(3)]
        r, = e.task_rows(records, "type", A, B)
        self.assertEqual((r["plus"], r["minus"], r["stable_n"]), (2, 1, 2))
        self.assertAlmostEqual(r["delta"], 1/3)
        self.assertEqual(r["stable_delta"], 0)
        self.assertEqual((r["same_D"], r["generation_changes"]), (0, 3))
        grid = e.grid_row(records, A, B)
        self.assertAlmostEqual(grid["recall"], .5)
        self.assertAlmostEqual(grid["area"], .7)
        self.assertAlmostEqual(grid["jaccard"], 71/73)
        self.assertEqual(grid["new_rows"], 1)
        self.assertEqual(grid["delta_recall"], -.5)

    def test_missing_locations_no_imputation(self):
        group = [view(i) for i in range(3)] + [view(i, False) for i in range(3)]
        del group[0].questions["location"]
        tables = e.analyze(group)
        late = tables["late"]
        self.assertEqual(len(late), 24)
        self.assertEqual({row["n"] for row in late if row["kind"] == "location"}, {2})
        self.assertEqual({row["n"] for row in late if row["kind"] != "location"}, {3})
        self.assertTrue(all(row["p_holm"] >= row["p"] for row in late))

    def test_same_budget_per_image(self):
        with self.assertRaisesRegex(ValueError, "missing arm"):
            e.score_item(SimpleNamespace(labels=["A", "B"]), "A", {}, {}, None, 0., 0.)
        readings = {a: dict(option_ids=[1, 2], pre_position_hash="a", visual_hash="a", text_n=20,
                            grid=[[1,48,48]], n=576, input_hash="b", option_logits=[0., 1.],
                            raw_response="B", generated_ids=[2]) for a in e.ARMS}
        readings[A]["raw_response"] = "A"
        with self.assertRaisesRegex(ValueError, "replay coverage"):
            e.score_item(SimpleNamespace(labels=["A", "B"]), "A", readings, {}, None, 0., 0.)
