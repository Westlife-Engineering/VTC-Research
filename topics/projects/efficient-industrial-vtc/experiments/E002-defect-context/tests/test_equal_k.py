"""Synthetic direct comparisons of two selectors, paired by workpiece."""
from copy import deepcopy
from unittest import TestCase

import equal_k as e


def example():
    rows = []
    for i in range(4):
        for side in e.SIDES:
            vis = side == "visible"
            values = {}
            for name, k in e.binary_shift.ARMS[1:]:
                s0 = name == "s0"
                row = dict(s=int(vis) if s0 else .5, type=int(s0), alarm=int(vis and s0))
                if vis:
                    row.update(hit=1, area=.5, recall=.25 if s0 else .375)
                if i != 2 or not vis:
                    row.update(location=int(not s0), both=0)
                values[name, k] = row
            rows.append(dict(view=side+str(i), plan=dict(pair_id=str(i)), category=i % 2, side=side, values=values))
    return rows


def get(table, task, side="visible"):
    return next(r for r in table if r["metric"] == task and r["side"] == side)


class EqualKTests(TestCase):
    def test_events_and_holm(self):
        table = e.compare(example()[::-1], "all", 31)
        self.assertEqual(len(table), 52)
        self.assertEqual(sum("p_holm" in r for r in table), 32)
        typ = get(table, "type")
        self.assertEqual((typ["p"], typ["p_holm"], typ["increased"], typ["decreased"]), (.125, 1, 4, 0))
        self.assertEqual(get(table, "location")["delta"], -1)
        self.assertEqual(get(table, "both")["n"], 3)
        self.assertEqual(get(table, "both", "normal")["n"], 4)
        self.assertEqual(get(table, "both", "normal")["both_0"], 4)
        self.assertEqual(get(table, "recall")["delta"], -.125)
        self.assertEqual(get(table, "alarm", "normal")["p"], 1)
        self.assertTrue(all("p" not in r for r in e.compare(example(), "disjoint", 31)))

    def test_tied_score_ranking(self):
        table = e.compare(example(), "all", 25)
        for task in e.SCORES:
            row = get(table, task, "paired")
            self.assertEqual((row["delta"], row["lo"], row["hi"]), (.5, .5, .5))

    def test_pair_checks(self):
        rows = example()
        for bad in (rows[:-1], rows+rows[:2]):
            with self.assertRaises(ValueError):
                e.compare(bad, "all", 12)
        wrong = deepcopy(rows)
        wrong[0]["category"] = 3
        with self.assertRaises(ValueError):
            e.compare(wrong, "all", 12)
        del rows[0]["values"]["s0", 192]["location"]
        with self.assertRaises(ValueError):
            e.compare(rows, "all", 12)

    def test_matched_differences(self):
        record = e.paired([1, 0, 1, 0], [1, 1, 0, 0], [1, 2, 3, 4], 20, 42, True)
        self.assertEqual([record[k] for k in ("both_1", "both_0", "increased", "decreased")], [1]*4)
        self.assertEqual([record[k] for k in ("delta", "lo", "hi")], [0]*3)
        for v in ([1, .5], [1, 2], [0, float("nan")], [0]):
            with self.assertRaises(ValueError):
                e.paired([0, 1], v, [1, 2], 5, 42, True)
