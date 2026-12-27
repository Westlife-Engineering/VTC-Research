"""Configuration invariants on small symbolic timing designs. No run records."""
import unittest
import stage_timing as t


class StageTimingTest(unittest.TestCase):
    def test_no_duplicate_targets(self):
        for sizes in (["Full"],["resize616"],["resize532"],["Full","resize616","resize532"]):
            scales={a:dict(chosen=sizes[i%len(sizes)]) for i,a in enumerate(t.TARGETS)}
            arms,pairs,facts=t.structure(scales)
            quality,tags=t.sources(arms)
            self.assertEqual(len(arms),19+len(set(sizes)-{"Full"}))
            self.assertEqual(set(arms),set(quality))
            self.assertEqual(len(pairs),len(set(pairs)))
            self.assertTrue(all(a in arms and b in arms and a!=b for a,b in pairs))
            self.assertEqual(set(t.TARGETS),set(t.EXTRAS))
            self.assertEqual(set(tags),set(quality.values()))
            self.assertFalse(any(tag.startswith("G") for tag in tags))
            for k in t.TARGETS:
                self.assertIn((k,scales[k]["chosen"]),pairs)
                self.assertIn((k,"P61-160510"),pairs)
                self.assertIn((k,"ag"),pairs)
                self.assertIn((k,"merger-only"),pairs)
            self.assertEqual(facts["mean_action"],["u09_full","e17_p_no_mean","m15_p_lf_j","c18_p_j"])

    def test_extensions(self):
        self.assertEqual(t.PROGS["ag_random_8"],"reduced")
        self.assertEqual(t.PROGS["c18_p_j"],"live_cuts")
        self.assertEqual(t.PROGS["u20_host"],"two_cell_router")
        self.assertEqual(t.PROGS["u09_early"],"prefix_router")
        self.assertEqual(t.direct("resize616"),"V00")
        self.assertEqual(t.direct("resize532"),"V02")
        with self.assertRaises(AssertionError):t.direct("b6_p_bin")
        with self.assertRaises(AssertionError):t.structure({})


if __name__=="__main__":
    unittest.main()
