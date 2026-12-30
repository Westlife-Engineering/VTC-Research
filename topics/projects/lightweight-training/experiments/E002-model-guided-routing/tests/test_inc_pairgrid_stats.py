"""Synthetic Z4 checks. No model, GPU or sample files."""
from collections import defaultdict
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from e002 import inc_pairgrid_stats as z
from tests.test_inc_compact_stats import synthetic

grid = z.grid


def fixture(n):
    data, old = synthetic(n)
    for s in grid.SUPPORTS:
        for j, m in enumerate(z.MODES[1:], start=1):
            arm = grid.name(s, m)
            cells = json.dumps(list(range(j, j+12)))
            group = data[arm] = {}
            for i, case in data[grid.name(s, "a")].items():
                group[i] = dict(case, arm=arm, mode=m, cells_v=cells, anchors_v=cells,
                                g_v=str(float(case["g_v"])+j), vote_v="upper-right",
                                vote="0" if case["vote"] else "")
        for m in ("b", "c", "i"):
            del data[grid.name(s, m)]
    return data, old


class PairGridTests(unittest.TestCase):
    def setUp(self):
        self.decisions = [dict(mode=m, support=s, reference=grid.name(s, "a"), metric=k, passed=1)
                          for m in z.MODES[1:] for s in grid.SUPPORTS for k in z.compact.LIMITS]
        self.paired = [dict(mode=m, support=s, reference=grid.name(s, r), metric=k,
                            contrast=z.GAINS.get(k, -.02), lo=.001 if k in z.GAINS else -.05)
                       for m, r in z.CONTRASTS for s in grid.SUPPORTS for k in (*z.GAINS, *z.TASKS)]

    def screen(self, *failing):
        for row in self.decisions:
            row["passed"] = int(not (row["mode"] in failing and row["support"] == "R2"
                                     and row["metric"] == "N_location"))
        return z.screening(self.decisions, self.paired)[1]

    def test_priority_and_full_length_control(self):
        for i, mode in enumerate(z.ORDER):
            self.assertEqual(self.screen(*z.ORDER[:i])["preferred"], mode)
        result = self.screen(*z.ORDER)
        self.assertTrue(result["w_only"])
        self.assertIsNone(result["preferred"])
        self.assertTrue(self.screen(*z.MODES[1:])["none_passed"])
        self.assertFalse(self.screen()["content"]["p"]["eligible"])
        self.assertTrue(self.screen("q")["content"]["p"]["supported"])

    def test_same_gain_both_references_both_supports_and_no_task_harm(self):
        def claim():
            return self.screen("q", "r")["content"]["f"]
        self.assertTrue(claim()["supported"])
        for row in self.paired:
            if row["mode"] == "f" and row["support"] == "R1" and row["metric"] == "batch_hit10":
                row["lo"] = 0.
        self.assertEqual(claim()["gain_metrics"], ["within_auc"])
        for row in self.paired:
            if row["reference"] == grid.name("R2", "p") and row["metric"] == "within_auc":
                row["contrast"] = .009
        self.assertFalse(claim()["supported"])
        for row in self.paired:
            if row["metric"] == "batch_hit10":
                row["lo"] = .001
            if row["reference"] == grid.name("R1", "r") and row["metric"] == "V_type":
                row["contrast"] = -.0201
        self.assertEqual(claim()["gain_metrics"], ["batch_hit10"])
        self.assertFalse(claim()["supported"])

    def test_both_sizes_contrasts_and_geometry(self):
        for n in (360, 720):
            out, screen = z.summarize(*fixture(n), draws=8)
            self.assertEqual(len(out["decision"]), 80)
            self.assertEqual(len(out["advantage"]), 36)
            self.assertEqual(screen["preferred"], "q")
            paired = {(row["support"], row["mode"], row["reference"], row["metric"]): row
                      for row in out["paired"]}
            for s in grid.SUPPORTS:
                for m, r in (*z.CONTRASTS, ("p", "a"), ("q", "global"), ("f", "full")):
                    for key in z.compact.LIMITS:
                        self.assertEqual(paired[s,m,grid.name(s, r),key]["contrast"], 0.)
                fw = s, "f", grid.name(s, "w")
                self.assertEqual(paired[(*fw, "fixed_tiny_hit10")]["n"], n//2)
                self.assertAlmostEqual(paired[(*fw, "g16_v")]["contrast"], -4.)
                self.assertLess(paired[s,"p",grid.name(s, "a"),"V_vote"]["contrast"], 0.)
            self.assertTrue(any(row["cells_v_shared"] < 12 for row in out["details"] if row["mode"] == "f"))

    def test_only_pairgrid_relaxes_geometry(self):
        root = Path("/synthetic")
        data, old = fixture(360)
        pairs = {i: {k:v[k] for k in grid.IDENTITY} for i,v in data["core12.pool"].items()}
        controls = {a:g for a,g in data.items() if g["0"]["mode"] in ("a", *grid.CONTROLS)}
        rows = [dict(r, location_v="upper-left", location_n="no-visible-defect")
                for group in data.values() if group["0"]["mode"] in z.MODES for r in group.values()]
        meta = dict(root=str(root), n=360, manifest=grid.X_MANIFEST, sha={"cases.csv":"synthetic"})
        def read(path, hashes):
            return b"" if path.suffix == ".jsonl" else (z.compact.sha(b"")+" questions.jsonl").encode()
        with patch.object(grid.fuse, "cohort", return_value=(pairs, {}, grid.X_MANIFEST)), \
             patch.object(grid, "controls", side_effect=lambda *_: (defaultdict(dict, controls), old)), \
             patch.object(grid.audit, "load", return_value=meta), patch.object(grid.audit, "rows", return_value=rows), \
             patch.object(z.compact, "read", read), \
             patch.object(z.compact, "check_answers", lambda r, qs, role, side: r.get("location_"+side)):
            with self.assertRaisesRegex(ValueError, "changed geometry"):
                z.compact.load(root, modes=z.MODES)
            _, _, actual, _ = z.load(root)
            self.assertEqual(actual[grid.name("R1", "f")]["1"]["vote"], 0)
            rows[-1]["anchors_v"] = "[]"
            with self.assertRaisesRegex(ValueError, "changed geometry"):
                z.load(root)


if __name__ == "__main__":
    unittest.main()
