from unittest import TestCase

from ivt.alarms import decision, compare, summary
from ivt.tables import design
from bank import historical_cutoff


class Alarms(TestCase):
    def test_clean_vs_bad(self):
        a = {"raw_response":" No. "}
        self.assertIsNone(decision(a, {}, "generated"))
        self.assertEqual(decision(a, {}, "period"), 0)
        self.assertEqual(decision({"raw_response":"YES"}, {}, "generated"), 1)
        self.assertIsNone(decision({"raw_response":"I think yes"}, {}, "period"))

    def test_fixed_threshold_and_missing(self):
        images, weights = design("legacy")
        clicks = []
        for im in images:
            s = historical_cutoff("D", im["source"], im["category"], 576)
            clicks.append(dict(id=im["id"], s=s, arm="uniform-8", k=72, fixed=0, stop="eos", raw_response=""))
        a = summary(clicks, images, "common")
        self.assertEqual(a["n"], a["equal_cut"])
        self.assertEqual(a["tp"] + a["fp"], 0)
        self.assertEqual(a["micro_n"], 11)
        b = summary(clicks, images, "generated")
        self.assertEqual(b["n"], b["invalid"])
        self.assertEqual(b["correct"], 0)
        c = [dict(r, raw_response="Yes" if im["gold"] else "No") for r, im in zip(clicks, images)]
        row = compare(clicks, c, images, weights, "generated")
        self.assertEqual((row["regained"], row["retention"], row["delta"]), (100, None, 1.))
        with self.assertRaises(ValueError):
            summary(clicks, images, "old")
        with self.assertRaises(AssertionError):
            summary(clicks[::-1], images, "common")
