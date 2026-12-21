import unittest

from dose_endpoints import cell, direction, responses, summarize


class Endpoints(unittest.TestCase):
    def test_direction(self):
        self.assertEqual(direction("positive", "positive"), "positive")
        self.assertEqual(direction("negative", "positive"), "opposite")
        self.assertEqual(direction("positive", "degenerate"), "undetermined")
        self.assertEqual(direction("no-data", "negative"), "missing-question")
        self.assertEqual(direction("no-data", "absent"), "unpaired-range")

    def test_votes_and_leave_one_category_out(self):
        objects = [("a", True, [[0, 1], [0, 1], [1, 0]]),
                   ("a", False, [[0, 1], [1, 0], [1, 1]]),
                   ("b", True, [[1, 0], [1, 0], [0, 0]])]
        x = summarize(objects, 2)
        self.assertEqual((x["up"], x["down"]), (1., 4/3))
        self.assertEqual((x["positive_pieces"], x["negative_pieces"], x["tied_pieces"]), (1, 1, 1))
        self.assertEqual((x["singleton_pieces"], x["no_d"]), (1, 1))
        self.assertEqual((x["min_drop_class"], x["max_drop_class"]), (-2/3, 1/6))
        self.assertIsNone(summarize(objects[:2], 2)["max_drop_class"])

    def test_counts_and_endpoint_must_agree(self):
        row = dict(doses="[0,1]", design_n="1", design_pieces="1", design_range_present="1",
                   design_interval="unavailable", design_before="0", design_after="1",
                   design_delta="1", design_up="1", design_down="0", design_lo="", design_hi="")
        one = [("a", True, [[0, 1]] * 3)]
        self.assertEqual(cell(row, "design", one)["rates"], [0., 1.])
        for bad in (dict(design_n="2"), dict(design_range_present="0"), dict(design_up="0.5")):
            with self.assertRaises(ValueError):
                cell(row | bad, "design", one)

    def test_geometry_and_exact_threshold(self):
        p = {"unique": {"orig": [0, 4], "low": [0, 3], "high": [0, 1]},
             "regions": {"target": [0], "near1": [1, 2], "protected": [2]}}
        rows = [dict(seed=s, m=1, k=2, name="context-dose-near1", original_path_id="orig",
                     actual_doses=[["dose-0", 0], ["dose-1", 1]],
                     arms=[dict(name="dose-0", path_id="low"), dict(name="dose-1", path_id="high")])
                for s in (42, 43, 44)]
        q = {"binary": {"answers": {path: dict(option_ids=[9454, 2753], yes=s, no=0., s=s)
                                    for path, s in (("low", -1.), ("high", 0.))}}}
        hit, scored = responses(p, rows, q, -1.)
        self.assertTrue(hit)
        self.assertEqual(scored["binary"], [[0, 1]] * 3)
        for invalid in ([1, 3], [0, 2], [0, 1, 4]):
            p["unique"]["high"] = invalid
            with self.assertRaises(ValueError):
                responses(p, rows, q, -1.)
