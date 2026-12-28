"""Synthetic M1 geometry and metric checks. No accelerator or model."""
import unittest

from lt.merge_audit import fixed_groups, groups, layout, observation, quadrant, specific
from lt.score_io import NONE

if __package__:
    from .test_score import view, predictions
else:
    from test_score import view, predictions


def slots():
    groups = fixed_groups(16)
    peak = [g[-1] for g in groups]
    values = list(range(1,17))
    mix = [max(0,(v-4)/12) for v in values]
    alpha = dict(merge_anchor=[0]*16, merge_mean=[0]*16, merge_peak=[1]*16, merge_mix=mix,
                 merge_single=[0]*15+[1], merge_half=[.5]*16, merge_roll=mix[8:]+mix[:8],
                 reserve_mean=[0]*16, reserve_mix=mix, reserve_peak=[1]*16)
    return {r:dict(idx=peak if r!="merge_mean" else [g[0] for g in groups], sources=groups,
                   meta=dict(name=r,peaks=peak,selected_wide=values,peak_mix=coeff))
            for r,coeff in alpha.items()}


class MergeAuditTest(unittest.TestCase):
    def test_coverage_and_peak(self):
        for k in (16,64):
            bins = fixed_groups(k)
            self.assertEqual(sorted(i for g in bins for i in g),list(range(256)))
            self.assertTrue(all(len({quadrant(i) for i in g})==1 for g in bins))
        self.assertEqual(layout(slots(),16),255)

    def test_swap_and_mixture_drift(self):
        data = slots()
        data["merge_roll"]["meta"]["peak_mix"] = data["merge_mix"]["meta"]["peak_mix"]
        with self.assertRaisesRegex(ValueError,"roll"):
            layout(data,16)
        data = slots()
        data["merge_mix"]["meta"]["peak_mix"][6] += .1
        with self.assertRaisesRegex(ValueError,"weighting"):
            layout(data,16)
        data = slots()
        data["merge_single"]["meta"]["peak_mix"].reverse()
        with self.assertRaisesRegex(ValueError,"wrong mixture"):
            layout(data,16)

    def test_forced_rank_and_alarms(self):
        self.assertEqual(specific(dict(option_order=["b","a",NONE],logits=[0,0,1]),"a"),("b",1.5))
        row = view(1,"visible",2621)
        row.update(code="HS",loc="upper-left")
        pred = {p["field"]:p for p in predictions([row])}
        for f,p in pred.items():
            p["option_order"] = list(row["questions"][f]["option_ids"].values())
        pred["loc"]["pred"] = "E"
        pred["loc"]["logits"][-1] = 2
        r = observation(row,pred,1)
        self.assertTrue(r["follow"] and r["forced_both"] and r["alarm"])
        self.assertFalse(r["loc_alarm"] or r["loc"] or r["singles"])
        self.assertFalse(observation(row,pred,255)["follow"])

    def test_visible_only_and_tiny_boundary(self):
        rows = [view(1,"visible",1048),view(2,"visible",2621),view(3,"visible",2622),view(4,"normal",0)]
        for r in rows[:3]:
            r.update(code="HS",loc="upper-left")
        g = groups(rows,{"view1":0,"view2":255,"view3":7})
        self.assertEqual((g["tiny"],g["area_le_1048"],g["peak_wrong"],g["peak_right"]),
                         ([0,1],[0],[1],[0,2]))
