"""Synthetic CPU tests for the protocol and scorer, without any private asset."""
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import protocol as p
import evaluate as ev


def fixture(i, split="dev", y=0, cat="a"):
    return dict(id=str(i), group_id=str(i), pixel_sha=str(i), split=split, gold=y, category=cat,
                official="test" if split == "test" else "train")


class Study(unittest.TestCase):
    def test_split(self):
        rows = [fixture(i) for i in range(417)] + [fixture(i+500, y=1) for i in range(246)]
        refs, q = p.partition(rows)
        self.assertEqual((len(q), len(refs["a"])), (631, 32))
        self.assertEqual(p.partition(rows[::-1]), (refs, q))
        with self.assertRaises(ValueError):
            p.partition(rows + [dict(fixture("other", "test"), group_id="2")])
        with self.assertRaises(ValueError):
            p.partition([fixture("bad", "cal", 1)])
        self.assertEqual(len(p.partition(rows[:12])[0]["a"]), 12)

    def test_tie_selection(self):
        self.assertEqual(ev.auc([(0, 1), (1, 1)]), .5)
        self.assertEqual(ev.cutoff(list(range(20))), 18)
        self.assertAlmostEqual(ev.at_five([.9] * 20, [.9, 1., 0.]), 1.05)
        self.assertEqual(p.choose([.6] * 7), 0.)
        self.assertEqual(p.choose([.2, .7, .2, .68, .696, .69, .2]), 1.)
        self.assertEqual(len(p.arms("dev")), 21)
        with self.assertRaises(ValueError):
            p.arms("test")

    def test_joint(self):
        samples = {"x": fixture("x", "test"), "y": dict(fixture("y", "test", 1), micro=True)}
        scores = {"x": {"DY": 1., "V": 2.}, "y": {"DY": 2., "V": 1.}}
        cuts = ev.calibrate({"x": fixture("x", "cal")}, {"x": {"DY": 1., "V": 1.}})
        r = ev.summarize(samples, scores, cuts)
        self.assertEqual(r["metrics"]["DY"]["fpr"], 0)
        self.assertEqual(r["metrics"]["V"]["auroc"], 0)
        self.assertEqual(r["moves"]["V"]["micro"]["dy_only"], 1)
        self.assertEqual(r["moves"]["V"]["normal"]["other_only"], 1)

    def test_stale_calibration(self):
        with TemporaryDirectory() as folder:
            f, c = Path(folder)/"freeze", Path(folder)/"cuts"
            cfg = dict(protocol=p.identity("KSDD2", "dev"), curves={k:[.5]*7 for k in p.TUNED},
                       chosen={k:0. for k in p.TUNED})
            f.write_text(json.dumps(cfg))
            labels = set(p.arms("cal", f)) | {p.VISUAL}
            cuts = {"a": {k:dict(n=1, fp=0, ties=1, value=0.) for k in labels}}
            cal = dict(protocol=p.identity("VisA", "cal", f), images=1, banks={"a":"h"}, cuts=cuts)
            c.write_text(json.dumps(cal))
            with patch.object(p, "jobs", return_value=({"a":[]}, [fixture("n","cal")])):
                self.assertEqual(p.check_cuts("VisA", f, c), p.hashfile(c))
                with self.assertRaises(ValueError):
                    p.check_cuts("KSDD2", f, c)
                saved = cuts["a"].pop(p.VISUAL)
                c.write_text(json.dumps(cal))
                with self.assertRaises(ValueError):
                    p.check_cuts("VisA", f, c)
                cuts["a"][p.VISUAL] = saved
                c.write_text(json.dumps(cal))
                f.write_text(json.dumps(cfg) + " ")
                with self.assertRaises(ValueError):
                    p.check_cuts("VisA", f, c)

    def test_token_auc_ties_and_single_class(self):
        self.assertEqual(ev.localization([1., 0., 1., 0.], [[0], [1.]]), 5/6)
        self.assertIsNone(ev.localization([.1, .1], [[0, 1], [.5, .5]]))

    def test_prefix_uses_order_and_reconvergence(self):
        diag = defaultdict(list)
        sample = dict(gold=True, micro=True, target=[[31, 32], [1., 3.]])
        left = list(range(192))
        right = left.copy()
        right[31], right[32] = 32, 31
        ev.prefix_diagnostics(diag, sample, "DY", right)
        ev.compare_orders(diag, sample, left, right)
        self.assertEqual(diag["DY", "micro_top32_area"], [.75])
        self.assertEqual(diag["DY", "micro_top64_area"], [1.])
        self.assertEqual(diag["DY", "micro_top32_first_change_in_block"], [True])
        self.assertEqual(diag["DY", "micro_top64_different_set"], [False])
        self.assertEqual(diag["DY", "all_top32_jaccard_vs_same_weight_ST"], [31/33])

    def test_fpr_boundary_and_macro_average(self):
        samples = {i: fixture(i, "test", cat="a" if i < 10 else "b") for i in range(100)}
        samples.update({c: dict(fixture(c, "test", 1, c), micro=True) for c in "ab"})
        methods = ("DY", "V", "ST", "ST_match", "SP", "AN", "D", "A_max")
        cuts = {c: {m: {"value": 0.} for m in methods} for c in "ab"}
        scores = {i: {m: 0. for m in methods} for i in samples}
        scores[0].update(DY=1., ST=1., V=1.)
        scores[1]["DY"] = 1.
        report = ev.summarize(samples, scores, cuts)
        self.assertEqual(report["metrics"]["DY"]["fpr"], .02)
        self.assertEqual(report["metrics"]["DY"]["macro_fpr"], .1)
        self.assertEqual(set(report["fpr_gate"]), {"V", "ST", "ST_match"})
        self.assertTrue(report["fpr_gate"]["ST"]["within_1pp"])
        self.assertFalse(report["fpr_gate"]["ST_match"]["within_1pp"])


if __name__ == "__main__":
    unittest.main()
