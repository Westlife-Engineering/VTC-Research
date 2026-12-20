from types import SimpleNamespace
import unittest

from diagnostics.selection_audit import METHODS, BUDGETS, aggregate, geometry


def regions():
    return SimpleNamespace(target={9, 77}, near1={10, 15, 80}, near2={1, 92},
                           coverage=[.125 if i == 9 else (.375 if i == 77 else 0) for i in range(576)])


def fixture():
    return [dict(view=str(i), category="sample", tiny=i == 1, selector=m, k=k,
                 reference={"type": i != 1, "tau": True}, correct={"type": i != 2, "tau": True},
                 stable={"type": i != 1, "tau": True}, **geometry(regions(), range(start, start+k)))
            for m in METHODS for k in BUDGETS for i, start in enumerate((0, 60, 90))]


class SelectionTest(unittest.TestCase):
    def test_grid_and_area(self):
        found = geometry(regions(), list(range(72)))
        self.assertEqual([found[v] for v in ("hit", "intact", "recall", "area")], [1, 0, .5, .25])
        self.assertEqual([found[v] for v in ("d", "c1", "c2", "other")], [1, 2, 1, 68])

    def test_bad_layout(self):
        example = regions()
        for chosen in (list(range(71)), [2]*72, list(range(505, 577))):
            with self.assertRaises(ValueError):
                geometry(example, chosen)
        example.near1.add(9)
        with self.assertRaises(ValueError):
            geometry(example, list(range(72)))
        example = regions()
        example.coverage[77] = 0.
        with self.assertRaises(ValueError):
            geometry(example, list(range(72)))

    def test_transitions_missing_truth_and_denominators(self):
        rows = fixture()
        data = aggregate(rows, {"0", "1", "2"})
        self.assertEqual(len(data["coverage"]), 18)
        sel = [r for r in data["outcomes"] if r["selector"] == "s0" and r["k"] == 72 and r["scope"] == "all"]
        self.assertTrue(all(r["n"] == 0 for r in sel if r["metric"] in ("location", "both")))
        changes = {r["retained"]: r for r in sel if r["metric"] == "type"}
        self.assertEqual([changes[k]["n"] for k in ("all", "none", "partial", "complete")], [3, 1, 2, 0])
        self.assertEqual([changes["all"][k] for k in ("lost", "gained", "failed", "stable_n")], [1, 1, 1, 2])
        with self.assertRaises(ValueError):
            aggregate(rows + [rows[0]], {"0", "1", "2"})
        with self.assertRaises(ValueError):
            aggregate(rows[1:], {"0", "1", "2"})
