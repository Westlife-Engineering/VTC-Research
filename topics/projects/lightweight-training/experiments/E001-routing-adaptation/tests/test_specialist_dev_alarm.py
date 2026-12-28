"""Synthetic A13e tests with no access to experimental data."""
from unittest import TestCase
from itertools import product
import numpy as np

from lt import specialist_dev_alarm as da

sr = da.sr


def item(score=0,alarm=0,attr=1):
    return dict(vis_alarm=alarm,vis_score=score,type_hit=attr,loc_hit=1,singles=alarm*attr,
                type_strict=1,loc_strict=1,joint_strict=1)


def example():
    panels = {p:[dict(visibility=s,category=c) for s in da.ta.METRICS for c in "ABC"]
              for p in ("dev1","dev2")}
    mapping,obs = {},{}
    for a,r in product(sr.NETS,sr.ROUTES):
        start = a,"shared","start",0
        mapping[a,r,"start"] = start
        obs[(*start,r)] = [item() for _ in range(18)]
        for m,route in product(("base","slow"),sr.ROUTES):
            key = a,r,m,192
            mapping[a,r,m] = key
            win = r==route=="wide" and m=="base"
            # One third of visible items have wrong attributes despite an alarm.
            obs[(*key,route)] = [item(1,1,int(i!=2)) if win and i<3 else item()
                                  for i in range(9)]*2
        mapping[a,r,"chosen"] = mapping[a,r,"base" if a=="m512" else "slow"]
    return panels,obs,mapping


class SpecialistDevelopmentAlarm(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables = da.analyze(*example(),draws=32)

    def row(self,effect,metric,policy="chosen",arch="m512",panel="pooled"):
        value, = [r for r in self.tables["effects"] if
                  (r["effect"],r["metric"],r["policy"],r["arch"],r["panel"])==
                  (effect,metric,policy,arch,panel)]
        return value

    def test_selection_differences_and_exchange(self):
        for e in ("gain_wide","diagonal","diagonal_change","train_at_wide","interaction"):
            row = self.row(e,"rank_recall")
            for k in ("delta","lo","hi"):
                self.assertAlmostEqual(row[k],.8)
            self.assertEqual(self.row(e,"rank_recall",arch="t320")["delta"],0)
            self.assertEqual(self.row(e,"rank_normal_fpr")["delta"],0)
        self.assertEqual(self.row("train_at_div","rank_recall")["delta"],0)
        self.assertIsNone(self.row("diagonal_change","native_recall")["up"])
        self.assertAlmostEqual(self.row("gain_wide","rank_recall","slow_minus_base")["delta"],-.8)

    def test_joint_and_item_changes(self):
        native = self.row("gain_wide","native_singles")
        ranked = self.row("gain_wide","rank_alarm_and_both_hit")
        self.assertEqual((native["up"],native["down"],native["mass_up"]),(4,0,None))
        self.assertIsNone(ranked["up"])
        self.assertAlmostEqual(ranked["mass_up"],3.2)
        self.assertAlmostEqual(ranked["mass_down"],.4)
        self.assertAlmostEqual(ranked["delta"],4/6-.2)
        self.assertEqual(self.row("gain_wide","joint_strict")["delta"],0)
        self.assertEqual(self.row("gain_wide","native_singles",panel="dev1")["up"],2)

    def test_panel_specific_boundary(self):
        panels,obs,mapping = example()
        seq = obs["m512","shared","start",0,"wide"]
        for i in range(9,18):
            seq[i]["vis_score"] += 10
        tables = da.analyze(panels,obs,mapping,draws=12)
        values = {r["panel"]:r["tie_fraction"] for r in tables["points"]
                  if r["arch"]=="m512" and r["mode"]=="start" and r["route"]=="wide"}
        self.assertEqual(values,dict(dev1=.2,dev2=.2,pooled=.4))

    def test_recompute_boundary_under_product_resampling(self):
        y = np.array(["normal","normal","visible","invisible"])
        seq = [item(v) for v in (9,1,5,5)]
        w = np.array([[1,1,1,1],[0,2,2,2],[2,0,2,2]])
        data,meta = da.ta.outcomes(y,seq,w)
        self.assertAlmostEqual(meta["tie_fraction"],.4)
        stats = da.ta.rates(y,w,data)
        np.testing.assert_allclose(stats["rank_normal_fpr"][0],.2)
        np.testing.assert_allclose(stats["rank_recall"][0],[0,1,0])
        np.testing.assert_allclose(stats["rank_invisible_fpr"][0],[0,1,0])

    def test_reject_missing_arm_or_inconsistent_joint(self):
        panels,obs,mapping = example()
        key = next(iter(obs))
        obs[key][0]["singles"] = 1
        with self.assertRaisesRegex(ValueError,"native or strict"):
            da.analyze(panels,obs,mapping,draws=8)
        del obs[key]
        with self.assertRaisesRegex(ValueError,"unpaired"):
            da.analyze(panels,obs,mapping,draws=8)

    def test_reject_training_panel_and_changed_parent_table(self):
        ref = dict(arch="m512",train="shared",mode="start",step=0,
                   label=sr.label(("m512","shared","start",0)),parent="test",labels=["train"])
        with self.assertRaisesRegex(ValueError,"labels"):
            da.frozen(dict(runs=[ref],training=[dict(run="test")]),{})
        with self.assertRaisesRegex(ValueError,"replay"):
            da.ta.replay({"effects":[dict(delta=1)]},{"outputs":{"effects.csv":"wrong"}})
