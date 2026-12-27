"""D23h. In-memory synthetic checks only."""
from collections import Counter, defaultdict
import unittest

import numpy as np

import donor_audit as da


def sample(label=0, role="A", group_id="a"):
    return dict(dataset="D", product="p", role=role, label=label, tiny=bool(label), group_id=group_id)


def prediction(score):
    return dict(score=score, hit=None, defect=None)


class TestDonors(unittest.TestCase):
    def test_alarm_direction_and_ties(self):
        x = da.alarms(sample(), prediction(3), prediction(2), 2, 1)
        self.assertEqual((x["reference_alarm"],x["fixed_alarm"],x["alarm"]), (1,0,1))
        self.assertEqual((x["fixed_rescued"],x["recal_rescued"],x["threshold_change"]), (1,0,1))
        x = da.alarms(sample(1), dict(score=2,hit=1,defect=2), dict(score=3,hit=2,defect=2), 2, 3)
        self.assertEqual((x["fixed_rescued"],x["recal_rescued"],x["ref_all"],x["all_hit"]), (1,0,0,1))
        x = da.alarms(sample(), prediction(1), prediction(3), 2, 2)
        self.assertEqual((x["fixed_lost"],x["recal_lost"]), (1,1))

    def test_calibration_only(self):
        ids = {str(i):sample(role="calibration") for i in range(20)}
        ids["a"] = sample(1)
        values = {arm:{sid:prediction(900 if sid=="a" else int(sid)) for sid in ids} for arm in da.METHODS}
        row = dict(dataset="D",product="p",calibration=20,
                   thresholds={a:dict(point=18) for a in da.METHODS})
        self.assertEqual(da.calibration(ids,values,dict(products=[row]))["D","p"][da.BIN],18)
        row["thresholds"][da.SWAP]["point"] = 19
        with self.assertRaises(ValueError):
            da.calibration(ids,values,dict(products=[row]))

    def test_bin_capacity_and_same_ordered_bands(self):
        a = np.zeros(576, np.float32)
        a[25] = 1
        # All 24 selected members of the first tied band must remain selected.
        order = list(range(24))+[24,26,25]
        new = list(range(1,24))+[0,27,28,25]
        r = da.geometry(a, order, new, True)
        self.assertEqual(r["full_bin_rows"],24)
        self.assertEqual(r["bin_max_displaced"],3)
        self.assertEqual(r["bin_overlap_numerator"],24**2+2**2+1)
        self.assertEqual((r["peak_in_parent"],r["peak_retained"]),(1,1))
        common = da.overlap(order,new)
        self.assertEqual((common["first_kept"],common["first_unchanged"],common["displaced"]),(1,0,2))
        bad = new[:]
        bad[0],bad[-1] = bad[-1],bad[0]
        with self.assertRaises(ValueError):
            da.geometry(a,order,bad,True)

    def test_locked_donors_and_posthoc_sizes(self):
        ids = {"a":sample(1), "b":sample(group_id="b")}
        expected = {"a":"b","b":"a"}
        orders = {"a":list(range(192)), "b":list(range(192,384))}
        plan = {i:dict(order=orders[i],branch="L",donor=j) for i,j in expected.items()}
        vals = {a:{} for a in da.METHODS}
        for sid,other in expected.items():
            for arm in da.METHODS:
                owner = other if arm == da.SWAP else sid
                orig = orders[sid]
                order = [575-i for i in orig] if arm == da.ROTATE else orders[owner]
                vals[arm][sid] = dict(visual_hash=sid, donor=owner, order=order, branch="L",
                                      shared=len(set(orig)&set(order)), score=int(arm==da.SWAP),
                                      defect=None, hit=None)
        self.assertEqual(da.donors_for(ids, plan, vals), expected)
        cuts = {("D","p"):dict.fromkeys(da.METHODS, 0)}
        d,b,t = da.collect(ids, vals, expected, cuts, lambda _: np.zeros(576,np.float32), lambda: None)
        self.assertEqual(len(b),2*len(da.ARMS))
        self.assertEqual(d["D","p","A","L","tiny","normal",2]["fixed_rescued"],1)
        self.assertEqual(d["D","p","A","L","normal","tiny",2]["recal_lost"],1)
        ids["a"].update(label=0,tiny=False)
        self.assertEqual(da.donors_for(ids, plan, vals), expected)
        ids["a"]["group_id"]="b"
        with self.assertRaises(ValueError):
            da.donors_for(ids, plan, vals)

    def test_s23_reconciliation(self):
        totals = defaultdict(Counter)
        pairs = []
        for ds in ("a","b"):
            for arm in da.ARMS:
                for size in ("tiny","normal"):
                    totals[ds,"A",size,arm].update(images=2, reference_alarm=1, fixed_alarm=0,
                                                  fixed_lost=int(size=="tiny"), fixed_rescued=int(size=="normal"),
                                                  alarm=1, recal_lost=1, recal_rescued=1)
                metrics = ("tiny_recall","recall","fpr")
                pairs.append(dict(dataset=ds,candidate=arm,reference=da.PARENT,
                                  transitions={m:dict(n=2,rescued=1,lost=1) for m in metrics},
                                  fixed_threshold={m:dict(point=-50) for m in metrics},
                                  **{m:dict(point=0) for m in metrics}))
        self.assertEqual(da.verify(dict(pairs=pairs),totals),24)
        pairs[0]["transitions"]["fpr"]["lost"]=0
        with self.assertRaises(ValueError):
            da.verify(dict(pairs=pairs),totals)


if __name__ == "__main__":
    unittest.main()
