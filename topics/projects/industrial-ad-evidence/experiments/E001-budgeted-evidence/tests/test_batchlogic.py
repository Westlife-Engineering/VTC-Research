import unittest
from batchlogic.design import edges, PAIRS, RECORDS, RULES, truth, parse


class TestLogic(unittest.TestCase):
    def test_truth(self):
        expect = ("011000", "010110", "010101", "100100")
        for r in RECORDS:
            q = truth(r)
            self.assertEqual("".join(str(int(q[k])) for k in RULES), expect[r.count("2")])
            self.assertTrue(all(q[a] != q[b] for a, b in PAIRS))
        self.assertFalse(any(x is not None for x in truth("120").values()))

    def test_edges(self):
        self.assertEqual(len(set(edges())), 12)
        for x, y, p in edges():
            self.assertEqual([j for j in range(3) if x[j] != y[j]], [p])
        self.assertEqual([sum(truth(x)[k] != truth(y)[k] for x, y, p in edges())
                          for k in RULES], [3, 3, 3, 3, 9, 9])

    def test_parse(self):
        self.assertIs(parse(dict(raw="No.", stop="eos")), False)
        self.assertIsNone(parse(dict(raw="No.", stop="eos"), strict=True))
        self.assertIsNone(parse(dict(raw="Yes..", stop="eos")))
        self.assertIsNone(parse(dict(raw="2", stop="cap"), digit=True))
        self.assertIsNone(parse(dict(raw="0", stop="eos"), digit=True))
