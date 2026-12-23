"""Guard the extra across-head checks and unequal eligible-view counts."""
from copy import deepcopy
import unittest

from residual_tables import cross_replay, joined


def question(letter, scores=(2, 1)):
    row = dict(raw_response=letter, generated_ids=[ord(letter)], first_id=ord(letter),
               first_hash=letter, option_logits=list(scores))
    return dict(question_id="q", labels=["A", "B"], kind="location", truth="A", answers={"o": row},
                replays={"o": [deepcopy(row) for _ in range(3)]})


def scope(names, margin, swaps, before, gain, loss):
    return dict(view_ids=names, scope=dict(swaps=swaps),
                initial=dict(n=len(names), effects={"margin": {"mean": margin}},
                             transitions={"strict": dict(reference_correct=before,
                                                        wrong_to_right=gain, right_to_wrong=loss,
                                                        net=gain-loss)}))


class TestResidualTables(unittest.TestCase):
    def test_cross_head_flip_requires_both(self):
        x, y = question("A"), question("B", (1, 2))
        self.assertIn("output-change", cross_replay(x, y, "o", "o", -1, 0))
        x["replays"].clear()
        with self.assertRaisesRegex(ValueError, "three replays"):
            cross_replay(x, y, "o", "o", -1, 0)

    def test_tie_unstable_and_different_truth(self):
        x, y = question("A"), question("A", (1, 1))
        self.assertEqual(cross_replay(x, y, "o", "o", -1, 0), ["option-tie"])
        y["replays"]["o"][2]["first_id"] = 0
        with self.assertRaisesRegex(ValueError, "Unstable"):
            cross_replay(x, y, "o", "o", -1, 0)
        y["truth"] = "B"
        with self.assertRaisesRegex(ValueError, "Question mismatch"):
            cross_replay(x, y, "o", "o", -1, 0)

    def test_distinct_views_weighted_once(self):
        a = scope(["a"], 3, 2, 0, 1, 0)
        b = scope(["b", "c"], 0, 5, 1, 0, 1/3)
        observed = joined([a, b])
        self.assertEqual((observed["views"], observed["margin_delta"]), (3, 1))
        self.assertAlmostEqual(observed["strict_after"], 5/3)
        self.assertEqual((observed["min_swaps"], observed["max_swaps"]), (2, 5))
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            joined([a, a])

    def test_inconsistent_transition_counts(self):
        row = scope(["a"], 0, 2, 0, 1, 0)
        row["initial"]["transitions"]["strict"]["net"] = 0
        with self.assertRaisesRegex(ValueError, "Incorrect transitions"):
            joined([row])
