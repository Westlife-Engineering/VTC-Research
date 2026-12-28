"""Synthetic A13h checks without loading any real predictions."""
from unittest import TestCase

from lt import specialist_duration as sd


def fixture():
    panels = {p:[dict(visibility=s,category=c) for s in ("visible","normal","invisible") for c in "ABC"]
              for p in ("dev1","dev2")}
    obs = {}
    for g in sd.mid.GRID:
        for step in sd.STEPS:
            seq = []
            for i in range(18):
                visible = i%9<3
                hit = int(i%9!=0)
                alarm = int(visible and step==96)
                seq.append(dict(vis_alarm=alarm,vis_score=int(step==192 and visible and g==sd.mid.GRID[0]),
                                type_hit=hit,loc_hit=1,singles=hit*alarm,type_strict=1,loc_strict=1,joint_strict=1))
            obs[(*g,step)] = seq
    return panels,obs


class SpecialistDuration(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables = sd.analyze(*fixture(),draws=32)

    def result(self,metric,group=0):
        a,t,m = sd.mid.GRID[group]
        row, = [r for r in self.tables["effects"] if (r["panel"],r["metric"],r["arch"],r["train"],r["mode"])
                ==("pooled",metric,a,t,m)]
        return row

    def test_pairs_and_ties(self):
        self.assertEqual(len(self.tables["points"]),48)
        self.assertEqual(len(self.tables["effects"]),192)
        r = self.result("rank_recall")
        self.assertAlmostEqual(r["before"],.2)
        for f in ("delta","lo","hi"):
            self.assertAlmostEqual(r[f],.8)
        self.assertAlmostEqual(self.result("rank_recall",1)["delta"],0)
        self.assertEqual(self.result("native_recall")["delta"],-1)
        self.assertAlmostEqual(self.result("rank_invisible_fpr")["after"],.2)

    def test_both_attributes_denominator(self):
        r = self.result("rank_alarm_and_both_hit")
        self.assertEqual(r["n"],6)
        self.assertAlmostEqual(r["after"],4/6)
        self.assertAlmostEqual(r["up"],3.2)
        self.assertAlmostEqual(r["down"],0)
        self.assertEqual(self.result("native_singles")["down"],4)

    def test_panel_recalibration(self):
        panels,obs = fixture()
        for p in obs[(*sd.mid.GRID[0],96)][9:]:
            p["vis_score"] += 10
        points = sd.analyze(panels,obs,draws=8)["points"]
        self.assertEqual([points[i]["tie_fraction"] for i in (0,16,32)],[.4,.2,.2])

    def test_incomplete_or_inconsistent_pair(self):
        panels,obs = fixture()
        key = next(iter(obs))
        obs[key][0]["singles"] = 1
        with self.assertRaisesRegex(ValueError,"native or strict"):
            sd.analyze(panels,obs,draws=8)
        del obs[key]
        with self.assertRaisesRegex(ValueError,"unpaired"):
            sd.analyze(panels,obs,draws=8)

    def test_absent_product_within_subset(self):
        panels,obs = fixture()
        panels["dev2"][-1]["category"] = "B"
        tables = sd.analyze(panels,obs,draws=2)
        old = [dict(r,metric=sd.NATIVE[r["metric"]],products=r["subset_products"])
               for r in tables["effects"] if r["metric"] in sd.NATIVE]
        final = [dict(r,step="192") for r in tables["points"] if r["step"]==192]
        self.assertEqual(sd.parity(tables,old,final)["native_intervals"],88)
        sample = next(r for r in old if r["products"]==2)
        sample["up"] += 1
        with self.assertRaisesRegex(ValueError,"A13g mismatch"):
            sd.parity(tables,old,final)

    def test_parent_drift(self):
        old = [dict(r,metric=sd.NATIVE[r["metric"]]) for r in self.tables["effects"] if r["metric"] in sd.NATIVE]
        final = [dict(r,step="192") for r in self.tables["points"] if r["step"]==192]
        self.assertEqual(sd.parity(self.tables,old,final),dict(native=96,final=24,native_intervals=96))
        final[0]["boundary"] += 1
        with self.assertRaisesRegex(ValueError,"A13e mismatch"):
            sd.parity(self.tables,old,final)
        old[0]["before"] += .1
        with self.assertRaisesRegex(ValueError,"A13g mismatch"):
            sd.parity(self.tables,old,final)
