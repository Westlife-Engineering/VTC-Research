"""Synthetic paired audit fixtures, independent of any image or model."""
import unittest

from lt.map_audit import (NONE, QUADS, check_meta, destinations, evaluate, follow,
                          paired, peak, quadrant, summarize)


UL, UR, LL, LR = QUADS


def answer(loc, top, vis="Yes"):
    logits = {UL: 0.0, UR: 0.0, LL: 0.0, LR: 0.0, NONE: -1.0}
    logits[top] = 1.0
    if loc == NONE:
        logits[NONE] = 2.0
    return evaluate({"vis": (vis, {"Yes": 1., "No": 0.}), "loc": (loc, logits)}, UL)


def observation(a, b, tiny=True):
    return dict(panel="dev1", route="wide", truth=UL, visibility="visible", tiny=tiny,
                peak={"unique": True, "quad": UL, "value": .5, "gap": .1, "avg": .2,
                      "e2_shift": {"quad": LR}}, answers={"e1_map": a, "e2_shift": b})


class TestMapAudit(unittest.TestCase):
    def test_boundaries_and_odd_roll(self):
        self.assertEqual([quadrant(i) for i in (0, 119, 120, 127, 128, 135, 136, 255)],
                         [UL, UL, UR, UR, LL, LL, LR, LR])
        idx = [0, 1, 8, 16, 17, 32, 128, 136]
        target = destinations(idx, "within")
        self.assertEqual(target, [3, 4, 2, 5, 0, 1, 6, 7])
        self.assertEqual(destinations(idx, "shift"), [4, 5, 6, 7, 0, 1, 2, 3])
        meta = dict(evidence="map", control="within", donors=[4, 5, 2, 0, 1, 3, 6, 7],
                    selected_wide=[0.] * len(idx))
        q = dict(idx=idx, meta=meta, extra_sha256="00"*32)
        check_meta(q, "e2_within")
        meta["donors"] = target
        with self.assertRaises(AssertionError):
            check_meta(q, "e2_within")

    def test_unique_selected_peak_only(self):
        self.assertFalse(peak([4, 7], [.5, .5], True)["unique"])
        self.assertFalse(peak([4, 7], [.5, .500001], False)["unique"])
        self.assertTrue(peak([4, 7], [.5, .500001], True)["unique"])
        self.assertEqual(peak([4, 7, 8], [.5, .1, .6], True)["quad"], UR)

    def test_none_and_tied_truth(self):
        a = evaluate({"vis": ("No", {"No": 1, "Yes": 0}),
                      "loc": (NONE, {NONE: 7, UR: 4, UL: 4, LL: 1, LR: -1})}, UL)
        self.assertEqual((a["top"], a["rank"], a["credit"], a["true_none"]), (UR, 1.5, .5, -3))
        self.assertFalse(a["loc_ok"] or a["forced"] or a["called"] or a["joint"])
        self.assertTrue(a["tied"])

    def test_follow_counts_specific_errors(self):
        cases = [observation(answer(UL, UL), answer(LR, LR)),
                 observation(answer(LR, LR), answer(UL, UL), False),
                 observation(answer(UL, UL), answer(LL, LL)),
                 observation(answer(NONE, LR, "No"), answer(LR, LR))]
        rows = {r["split"]: r for r in follow(cases)}
        obs = rows["right_to_wrong"]
        self.assertEqual((obs["n"], obs["loc_dest_gain"], obs["loc_dest_loss"]), (4, 2, 1))
        self.assertEqual((obs["loc_truth_to_dest"], obs["loc_dest_to_truth"], obs["loc_truth_to_other_wrong"]), (1, 1, 1))
        self.assertEqual(rows["alarm_both_right_to_wrong"]["n"], 3)
        self.assertEqual(rows["tiny_right_to_wrong"]["top_dest_gain"], 1)
        cases[0]["peak"]["unique"] = False
        self.assertEqual(follow(cases[:1]), [])

    def test_paired_direction_and_conditioning(self):
        a = observation(answer(UL, UL, "No"), answer(NONE, UL))
        b = observation(answer(UL, UL), answer(UR, UR), False)
        rows = {r["split"]: r for r in summarize([a, b], "e2_shift", "e1_map")}
        self.assertEqual(rows["alarm_both"]["n"], 1)
        self.assertEqual(rows["visible"]["loc_ok_gain"], 2)
        self.assertEqual(rows["visible"]["joint_gain"], 1)
        self.assertEqual(rows["visible"]["forced_gain"], 1)
        self.assertEqual(rows["visible"]["none_to_hit"], 1)
        self.assertEqual(rows["visible"]["wrong_to_hit"], 1)
        with self.assertRaises(ValueError):
            paired([False], [True, False])


if __name__ == "__main__":
    unittest.main()
