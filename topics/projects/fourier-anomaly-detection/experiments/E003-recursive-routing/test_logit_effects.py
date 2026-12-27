"""Synthetic D91p checks. No accepted run or model required."""
from collections import Counter
from hashlib import sha256
from unittest.mock import patch
import unittest

import logit_effects as le


def sample(sid, role="A", kind="tiny", ds="test", prod="cell"):
    return dict(id=sid, dataset=ds, product=prod, role=role, label=int(kind != "normal"),
                tiny=kind == "tiny")


def reading(score, raw, branch, group):
    return le.Reading(score, raw, branch, raw, 0., (0, 1, group))


class LogitEffects(unittest.TestCase):
    def test_scope(self):
        c = le.config()
        self.assertEqual(c["parents"], ["R91", "D91", "D86"])
        self.assertEqual(c["samples"], ["A", "calibration"])
        self.assertEqual(len(set(c["arms"])), 28)
        self.assertEqual(len(le.HIGH), 10)
        self.assertTrue(set(le.HIGH) <= set(c["arms"]))

    def test_actual_sort_and_ties(self):
        # The last two groups trade places. Reusing the original calibration
        # order for the raw readout would return 1 instead of 0.5.
        rows = [(-1., -1., -1.)]*18+[(0., 0., 1.), (le.STEP/4, 0., .5)]
        cuts, fields = le.fit(rows)
        self.assertEqual(cuts, (0., 0., .5))
        self.assertEqual([fields[m+"_ties"] for m in le.MODES], [1, 2, 1])
        self.assertEqual([fields[m+"_above"] for m in le.MODES], [1, 0, 1])
        self.assertEqual(fields["rank"], 19)
        self.assertEqual(le.fit(rows+[(-3., -3., -3.)])[1]["rank"], 20)
        with self.assertRaises(ValueError):
            le.fit([])

    def test_nonmonotone_or_identical(self):
        flags, c = le.compare((le.STEP/4, 0., 0.), (0., 0., 0.))
        self.assertEqual(flags, (1, 0, 0))
        self.assertEqual((c["raw_ne_snap"], c["original_near"], c["original_to_raw_down"]), (0, 1, 1))
        flags, c = le.compare((0., 0., 1.), (0., 0., 0.))
        self.assertEqual(flags, (0, 0, 1))
        self.assertEqual((c["raw_ne_snap"], c["snap_to_raw_up"], c["original_to_raw_up"]), (1, 1, 1))
        flags, c = le.compare((-le.STEP, -le.STEP, -1.), (0., 0., 0.))
        self.assertEqual(flags, (0, 0, 0))
        self.assertEqual((c["original_below"], c["raw_error_over_step"]), (1, 1))

    def test_d86_csv_contract(self):
        rows = [dict(a=True, b=1./3, c=["x", "y"], d="x,y", e=None)]
        expected = 'a,b,c,d,e\n1,0.3333333,x|y,"x,y",\n'
        self.assertEqual(le.csv_hash(rows), sha256(expected.encode()).hexdigest())
        self.assertEqual(le.csv_hash([], empty_header=["id", "arm"]), sha256(b"id,arm\n").hexdigest())

    def test_unchanged_high_and_threshold_shift(self):
        arm = "r27_zero"
        arms = [le.d86.BASE, le.PARENT, arm]
        ids, obs = {}, {}
        for i in range(20):
            sid = str(i)
            ids[sid] = sample(sid, "calibration", "normal")
            for j, a in enumerate(arms):
                val = 1. if i == 19 else (le.STEP/4 if a == arm else 0.)
                obs[sid,a] = reading(val, 1. if i == 19 else 0., "L", j)
        for kind in ("normal", "tiny"):
            ids[kind] = sample(kind, kind=kind)
            for a in arms:
                obs[kind,a] = reading(le.STEP/4, 0., "H", 1)
        cases = []
        tables, thresholds, calls, stats = le.evaluate(ids, obs, arms, cases.append, lambda: None)
        obs86 = {k: (v.original,v.branch) for k,v in obs.items()}
        with patch.object(le.d86.st, "check_stop", return_value=None):
            old, cuts, _, _ = le.d86.summarize(ids, obs86, arms)
        le.crosscheck(tables, thresholds, old, cuts)
        self.assertEqual(calls["tiny", arm], (0, 0, 0))
        self.assertEqual(calls["tiny", le.PARENT], (1, 0, 0))
        self.assertEqual(stats["arm_rows"]["calibration"]["n"], 60)
        self.assertEqual(stats["arm_rows"]["A"]["n"], 6)
        self.assertTrue(all(len(row) == len(le.CASE) for row in cases))
        self.assertIn("100", {row[-1] for row in cases})
        _, high = le.contrasts(ids, obs, calls, arms, [arm])
        c = high["test", "*", "A", arm, "tiny_recall"]
        self.assertEqual((c["original_lost"], c["snap_kept_lost"], c["raw_kept_lost"]), (1, 0, 0))
        self.assertEqual(high["test", "*", "A", arm, "fpr"]["original_rescued"], 1)
        obs["tiny", arm] = reading(le.STEP/4, 0., "H", 2)
        with self.assertRaises(ValueError):
            le.contrasts(ids, obs, calls, arms, [arm])

    def test_pair_direction(self):
        c = le.difference((1, 0, 1), (0, 1, 0), True)
        self.assertEqual((c["original_rescued"], c["snap_new_lost"], c["raw_kept_rescued"]), (1, 1, 1))
        c = le.difference((1, 0, 1), (0, 1, 0), False)
        self.assertEqual((c["original_lost"], c["snap_new_rescued"], c["raw_kept_lost"]), (1, 1, 1))

    def test_sparse_products_and_guard(self):
        # Product C contributes zero tiny cases. Removing C must still be
        # listed as a failure whenever the complete tiny comparison fails.
        pairs, old = {}, []
        for ds in ("MVTec", "VisA"):
            for m in le.d86.METRICS:
                total = Counter()
                n = 0
                for prod in ("A", "B", "C"):
                    if m == "tiny_recall" and prod == "C":
                        continue
                    group = Counter()
                    for i in range(50):
                        fail = prod == "A" and i < (3 if m == "tiny_recall" else 1)
                        x, y = (int(fail), 0) if m == "fpr" else (0, int(fail))
                        group.update(le.difference((x, 0, 0), (y, 0, 0), m != "fpr"))
                    n += 50
                    pairs[ds,prod,"a",m] = group
                    total.update(group)
                pairs[ds,"*","a",m] = total
                old.append(dict(dataset=ds, arm="a", metric=m, n=n, passed=m != "tiny_recall",
                                diff={"tiny_recall":-3, "recall":-1, "fpr":1}[m],
                                passed_new=True, diff_new=0, new_failures=[],
                                raw_failures=["B", "C"] if m == "tiny_recall" else []))
        rows, gates = le.comparisons(pairs, old)
        self.assertEqual(len(rows), 6)
        self.assertEqual(len(gates), 1)
        self.assertEqual([gates[0][m+"_passed"] for m in le.MODES], [0, 1, 1])
        self.assertEqual(rows[0]["original_omission_failures"], "B|C")
        old[0]["passed"] = True
        with self.assertRaises(ValueError):
            le.comparisons(pairs, old)


if __name__ == "__main__":
    unittest.main()
