"""Synthetic frequency summaries only. Do not read any study artifacts."""
import unittest

from value import fusion as f


def panel(tie=False):
    main, pairs, timers, cells = [], [], [], []
    for arm in "LMHN":
        # A has fewer region hits, yet greater macro coverage. Macro gains
        # can coexist with more worsened than improved groups.
        values = {"Q11": (.32, .59, 150), "FLapEnergy": (.32, .59, 150),
                  "Q19": (.32 if tie else .2, .61, 184), "Q06": (.4, .5, 184)}
        for name in f._FUSIONS:
            values[name] = (.35, .56, 155)
        for name, (coverage, miss, hits) in values.items():
            base = dict(arm=arm, method=name, family="Q")
            main.append(dict(**base, ref="main", actual=.099, coverage=coverage, miss=miss,
                             images_available=926, tiny_images_scored=388, tiny_groups_scored=212,
                             tiny_regions_scored=784, tiny_regions_covered_50_draws=hits,
                             tiny_complete_miss_draws=200))
            n = 3 if name in f._FUSIONS else 2
            timers.append(dict(**base, platform="cuda", samples="104", calls="416", gpu="2",
                               p50_ms=n, p95_ms=2*n, peak_bytes=n*100))
        for name, (a, b, rule) in f._FUSIONS.items():
            controls = [a, b]
            if a == "Q11":
                controls.append(name.replace("FPhase", "FLap"))
            for parent in controls:
                mean, miss, _ = values[parent]
                pairs.append(dict(arm=arm, method=name, control=parent, candidate_mean=.35,
                                  opponent_mean=mean, delta=.35-mean, miss=.56-miss,
                                  change_groups=33, group_increased=14, group_decreased=19,
                                  group_tied=179, paired_groups=212, bootstrap_valid=2000,
                                  status="eligible", ci_low=-.1, ci_high=.2, miss_lo=-.1, miss_hi=.1,
                                  a2=.05, real=.01, worst_omission=-.03, omitted_at_min="x",
                                  without_vial=.02, fixed_support="False"))
            # 500 neither, 100 A only, 134 B only, 50 both.
            for i, (total, hit) in enumerate([(500, 8), (100, 70), (134, 30), (50, 47)]):
                lost = total-hit
                cells.append(dict(arm=arm, method=name, source_a=a, source_b=b, rule=rule,
                                  status=f._CELLS[i], regions=total, covered=hit, missed=lost,
                                  groups=15, images=30, first_gained=0 if i&1 else hit,
                                  first_lost=lost if i&1 else 0, second_gained=0 if i&2 else hit,
                                  second_lost=lost if i&2 else 0))
    return main, pairs, timers, cells


class FusionTests(unittest.TestCase):
    def test_both_directions_and_hierarchical_means(self):
        out = f._tables(*panel())
        self.assertEqual({k: len(v) for k, v in out.items()}, {"fusion":32, "fusion_changes":64})
        row = out["fusion"][0]
        self.assertEqual(row["strong_parent"], "Q11")
        self.assertAlmostEqual(row["delta_vs_strong"], .03)
        self.assertAlmostEqual(row["miss_delta_vs_strong"], -.03)
        self.assertEqual(row["net_groups"], -5)
        self.assertIs(row["fixed_support"], False)
        self.assertEqual((row["lap_control"], row["delta_vs_lap"]), ("FLapGraphSum", 0))
        self.assertEqual((row["neither_hit"], row["both_below_half"]), (8, 3))
        self.assertEqual((row["delta_p50_ms"], row["delta_p95_ms"], row["delta_peak_bytes"]), (1, 2, 100))
        a,b = out["fusion_changes"][:2]
        self.assertEqual((a["exclusive_kept"], a["exclusive_lost"], a["other_exclusive_gained"]), (70, 30, 30))
        self.assertEqual((b["exclusive_kept"], b["exclusive_lost"], b["other_exclusive_gained"]), (30, 104, 70))
        self.assertAlmostEqual(b["exclusive_retention"], 30/134)
        self.assertEqual((a["net_regions"], b["net_regions"]), (5, -29))
        for parent in out["fusion_changes"]:
            self.assertEqual(sum(parent[k] for k in ("both_hit","fusion_only_hit",
                                                     "parent_only_hit","both_below_half")), 784)
            self.assertEqual(parent["covered_regions"]-parent["parent_covered_regions"], parent["net_regions"])
            self.assertEqual(parent["fusion_only_hit"]-parent["parent_only_hit"], parent["net_regions"])
        chroma = next(r for r in out["fusion"] if r["method"]=="FLapChromaSum")
        self.assertEqual(chroma["strong_parent"], "Q06")
        self.assertIsNone(chroma["lap_control"])
        self.assertAlmostEqual(chroma["delta_vs_strong"], -.05)

    def test_tied_parent_no_posthoc_choice(self):
        out = f._tables(*panel(tie=True))
        self.assertIsNone(out["fusion"][0]["strong_parent"])
        self.assertIsNone(out["fusion"][0]["delta_vs_strong"])
        self.assertEqual(len(out["fusion_changes"]),64)
        self.assertIsNone(f._changes([(8,492),(0,0),(30,104),(47,3)],0)["exclusive_retention"])

    def test_missing_or_different_gpu_stays_empty(self):
        data = panel()
        data[2][0]["gpu"]="1"
        out = f._tables(*data)
        self.assertIsNone(out["fusion"][0]["delta_p95_ms"])
        self.assertIsNone(out["fusion_changes"][0]["delta_peak_bytes"])
        self.assertEqual(out["fusion_changes"][1]["delta_peak_bytes"],100)
        data[2].clear()
        self.assertIsNone(f._tables(*data)["fusion"][0]["p50_ms"])

    def test_reject_missing_duplicate_or_disagreeing_sources(self):
        for field, idx, value in [("tiny_groups_scored",0,210), ("tiny_regions_covered_50_draws",0,0),
                                  ("change_groups",1,19), ("miss",1,.7), ("first_gained",3,9),
                                  ("source_a",3,"Q06"), ("covered",3,50)]:
            with self.subTest(field=field):
                data = panel()
                data[idx][0][field]=value
                with self.assertRaises(ValueError):
                    f._tables(*data)
        data = panel()
        data[3].pop()
        with self.assertRaises(ValueError):
            f._tables(*data)
        data = panel()
        data[0].append(data[0][0])
        with self.assertRaises(ValueError):
            f._tables(*data)
