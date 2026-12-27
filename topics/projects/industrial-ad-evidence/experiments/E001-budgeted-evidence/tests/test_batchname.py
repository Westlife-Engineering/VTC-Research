import unittest
from batchlogic.names import question, MAPS, MODES
from batchlogic.design import prompts, RECORDS


class TestNames(unittest.TestCase):
    def test_number(self):
        for names in MAPS:
            for i in range(3):
                self.assertTrue(question(names, "number", i).endswith(prompts()[str(i+1)]))
                self.assertEqual(question(names, "number", i, "inline"), prompts()[str(i+1)])

    def test_name_rotation(self):
        for n in "XYZ":
            self.assertEqual(sorted(s.index(n) for s in MAPS), [0, 1, 2])
            self.assertEqual(len({question(s, "name", s.index(n), "inline") for s in MAPS}), 1)
            for s in MAPS:
                self.assertIn(f"named {n},", question(s, "name", s.index(n)))

    def test_crossing(self):
        for s in MAPS:
            for i in range(3):
                a, b = [question(s, mode, i) for mode in MODES]
                self.assertEqual(a.split("For ")[0], b.split("For ")[0])
                self.assertEqual([r[s.index(s[i])] for r in RECORDS], [r[i] for r in RECORDS])

    def test_wrong_middle(self):
        from batchlogic.namecheck import calc
        rows, deltas, rotation = [], [], []
        d = {("Y", r, "mean"): {s: {"bare": list(r), "number": list(r), "name": [r[0], "2", r[2]]}
                               for s in MAPS} for r in RECORDS}
        calc(d, "Y", ("mean",), rows, deltas, rotation)
        mid, = [x for x in rows if x["mode"] == "name" and x["pos"] == 2]
        self.assertEqual((mid["both"], mid["one"], mid["two"], mid["drift"]), (0, 0, 12, 0))
        self.assertTrue(all(x["loss"] == 12 for x in deltas if x["mode"] == "name" and x["pos"] == 2))
        self.assertTrue(all(x["pairs"] == 12 and x["stable"] == 12 for x in rotation))

    def test_swap_with_perfect_answers(self):
        from batchlogic.nameswap import ORDERS, ARMS, evaluate, placed
        from unittest.mock import patch
        labels, named, baseline, rows = [], {}, {}, []
        def answer(x):
            return dict(raw=x, stop="eos")
        for r in RECORDS:
            labels.append(dict(key=r, color="Y", record=r))
            named[r] = {a: {"XYZ": {m: list(map(answer, r)) for m in MODES}} for a in ARMS}
            baseline[r] = {a: {o: list(map(answer, placed(r, o))) for o in ORDERS} for a in ARMS}
            moved = {}
            for order in ORDERS[1:]:
                self.assertEqual(placed(placed("XYZ", order), order), "XYZ")
                moved[order] = {str(i): {m: answer(r[i]) for m in MODES}
                                for i in range(3) if order[i] != str(i+1)}
            rows.append(dict(key=r, out={a: moved for a in ARMS}))
        with patch("batchlogic.nameswap.table") as write:
            evaluate(rows, labels, named, baseline)
            self.assertEqual(write.call_count, 2)
            for call, n in zip(write.call_args_list, (24, 12), strict=True):
                records = call.args[1]
                self.assertEqual(len(records), n)
                for v in records:
                    self.assertEqual((v["before"], v["after"], v["gain"], v["loss"]), (8, 8, 0, 0))
