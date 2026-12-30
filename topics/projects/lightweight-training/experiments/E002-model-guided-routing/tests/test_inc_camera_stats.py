"""CPU-only, synthetic checks for matched camera contrasts and calibration."""
import unittest
from unittest.mock import patch

import numpy as np

from e002 import inc_camera_stats as cs
from e002.inc_score import cutoff
from e002.inc_stats import bootstrap


class CameraStatsTests(unittest.TestCase):
    def test_control_gate_excludes_all_copies_and_other_batch(self):
        # Include ties and a big shift between batches. Fit only to the donor.
        g = np.tile(np.repeat(np.arange(4), 5), 2)
        batch = np.repeat([1,2], 20)
        donor = np.arange(40)//3 + 100*batch
        n, v = donor+2, donor+4
        w = bootstrap(4, 40, 42)
        rates, flags = cs.gates(n, v, g, batch, w, cs.thresholds(donor,g,batch,w))
        for t in cs.TARGETS:
            for i, draw in enumerate(w):
                idx = np.repeat(np.arange(len(g)), draw[g])
                s = {}
                for b,j in set(zip(batch[idx],g[idx])):
                    use = idx[(batch[idx]==b)&(g[idx]!=j)]
                    s[b,j] = cutoff(donor[use], t/100)
                threshold = np.array([s[batch[p],g[p]] for p in idx])
                for prefix, vals in (("hit",v),("fp",n)):
                    key = prefix+str(t)
                    expected = vals[idx]>threshold
                    self.assertAlmostEqual(rates[key][i],expected.mean())
                    if i==0:
                        np.testing.assert_array_equal(flags[key],expected)
                        np.testing.assert_array_equal(flags["t"+str(t)],threshold)
        self.assertTrue(any(n==flags["t10"]))
        self.assertTrue(any(rates["fp10"]!=rates["fp10"][0]))

    def test_source_and_camera_interactions(self):
        controls, effects = cs.design("J7")
        self.assertEqual(controls["bc"],"ac")
        self.assertEqual(controls["db"],"ca")
        self.assertEqual(controls["dd"],"cc")
        self.assertEqual(len(controls),16)
        # Matched selection contributes 5, matched read 3, their product
        # another 2 but only when selection and read use the same object.
        def value(c):
            a,b = c
            x,y = int(a in "ac"),int(b in "ac")
            return 5*x+3*y+2*x*y*(a==b)
        def effect(name):
            return sum(weight*value(c) for c,weight in effects[name].items())
        self.assertEqual(effect("all.select"),5.5)
        self.assertEqual(effect("all.read"),3.5)
        self.assertEqual(effect("same.interaction"),2)
        self.assertEqual(effect("cross.interaction"),0)
        self.assertEqual(effect("same-cross.interaction"),2)
        self.assertEqual(effect("all.both"),9)

    def test_model_contrasts_share_draws_and_exclude_margins(self):
        controls, effects = cs.design("J5")
        self.assertEqual(controls["01"],"00")
        self.assertEqual(controls["11"],"10")
        self.assertEqual(controls["r1"],"00")
        stats = {}
        for model,offset in (("ad",.1),("qwen",0)):
            for cell in controls:
                values = np.array([.5,.2,.7,.3])+offset if cell=="01" else np.zeros(4)
                stats[model+"."+cell] = dict(control_fp10=values,D=values)
        rows = list(cs.intervals(stats,effects,360))
        diffs = [r for r in rows if r["model"]=="ad-qwen"]
        self.assertEqual({r["metric"] for r in diffs},{"control_fp10"})
        delta, = [r for r in diffs if r["contrast"]=="01-00"]
        for key in ("value","lo","hi"):
            self.assertAlmostEqual(delta[key],.1)

    def test_literal_false_alarm_transitions(self):
        a,b = np.array([1,0,0,0,1]),np.array([0,1,1,0,1])
        data = {"aa":{"first_fp":a},"ab":{"first_fp":b},"cc":{"first_fp":b}}
        rows = list(cs.transitions(data,{"aa":"aa","ab":"aa","cc":"cc"}))
        self.assertEqual(len(rows),2)
        r, = [r for r in rows if r["reference"]=="aa"]
        self.assertEqual((r["zero_to_one"],r["one_to_zero"],r["both_one"],r["both_zero"]),(2,1,1,1))

    def test_refuse_bad_split_hash(self):
        with patch.object(cs, "digest", return_value="altered"):
            with self.assertRaisesRegex(ValueError, "split hash"):
                cs.load_inputs([],cs.Path("."),{})


if __name__=="__main__":
    unittest.main()
