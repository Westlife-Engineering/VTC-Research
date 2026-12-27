import unittest
from reference.scores import summarize


class TestScores(unittest.TestCase):
    def test_ties(self):
        data = [dict(id=i, label=i>=20, tiny=i==20,
                     scores=dict(a_stop=i, a_new=0 if i==20 else i+3)) for i in range(22)]
        summary = summarize(data, data)
        a = summary["arms"]["a_new"]
        self.assertEqual(a["threshold"], 21)
        self.assertEqual(a["alarm"], dict(normal=1, all=1, tiny=0))
        self.assertEqual(a["vs_stop"]["removed"]["tiny"], 1)
        self.assertEqual(a["fixed"]["added"]["normal"], 3)
        self.assertEqual(a["auc"], .5)
        with self.assertRaises(ValueError):
            summarize(data, data[::-1])
        with self.assertRaises(ValueError):
            summarize(data+data, data+data)
