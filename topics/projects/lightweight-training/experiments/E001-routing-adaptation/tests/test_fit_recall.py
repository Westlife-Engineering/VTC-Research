"""Synthetic A6e checks. Never open a real panel or model."""
import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from lt import fit_recall as r


def panel():
    y = np.array(["normal"]*10+["visible"]*4+["invisible"]*2)
    score = np.array([4, 4, 2, 1, 0, 0, -1, -1, -1, -2, 5, 4, 4, 0, 4, 3.])
    data = dict(vis_score=score, vis_alarm=(score >= 0), vis_invalid=np.zeros(16),
                joint_strict=np.isin(np.arange(16), [11, 13]), singles=np.arange(16) == 10)
    return y, data


class Recall(unittest.TestCase):
    def test_boundary_and_raw_answers(self):
        y, data = panel()
        rows, _ = r.estimate(y, data, np.ones((3,len(y)), int))
        raw, margin0, discrete, mix, _, _, exact, tied = rows
        self.assertEqual((raw["raw_singles"], raw["triplet_count"], raw["recall_count"]), (1,2,4))
        self.assertEqual(margin0["recall_count"], 3)
        self.assertEqual((discrete["boundary"], discrete["normal_tied"]), (4,2))
        self.assertEqual((discrete["normal_fpr"], discrete["recall"], discrete["triplet"]), (0,.25,0))
        self.assertEqual((mix["tie_fraction"], mix["normal_fpr"], mix["invisible_fpr"]), (.5,.1,.25))
        self.assertEqual((mix["recall_count"], mix["triplet_count"]), (2,.5))
        self.assertEqual((exact["boundary"], exact["recall_count"], tied["tie_fraction"]), (2,3,0))
        self.assertEqual(exact["invisible_fpr"], 1)
        self.assertEqual(raw["auroc"], r.f.auroc(y == "visible", data["vis_score"]))

    def test_no_separation_and_bad_input(self):
        y, data = panel()
        w = np.ones((3,len(y)), int)
        data["vis_score"][:] = 1
        rows, _ = r.estimate(y, data, w)
        for row in rows[2:]:
            expected = row["target_pct"]/100 if row["mode"] == "interpolated" else 0
            self.assertAlmostEqual(row["recall"], expected)
            self.assertAlmostEqual(row["triplet"], .5*expected)
            self.assertAlmostEqual(row["normal_auroc"], .5)
        data["vis_score"][0] = np.nan
        with self.assertRaises(ValueError):
            r.estimate(y, data, w)
        with self.assertRaises(ValueError):
            r.product_counts(["a", "a", "b"])

    def test_draws_match_explicit_product_replicates(self):
        y, data = panel()
        w = r.product_counts(np.tile(np.arange(4), 4), 80)
        self.assertTrue((w[:,0] == w[:,4]).all())
        rows, stats = r.estimate(y, data, w)
        self.assertLess(rows[2]["invisible_fpr_draws"], 80)
        cuts = set()
        for j, copies in enumerate(w):
            score = data["vis_score"].repeat(copies)
            labels = y.repeat(copies)
            v, n, i = [labels == state for state in ("visible", "normal", "invisible")]
            expected_auc = r.f.auroc(v, score)
            self.assertAlmostEqual(stats["rank", None, "auroc"][0][j], expected_auc)
            boundary = sorted(score[n], reverse=True)[n.sum()//10]
            cuts.add(boundary)
            above, tied = score > boundary, score == boundary
            mass = (n.sum()/10-above[n].sum())/tied[n].sum()
            for method, alarm in (("discrete", above), ("interpolated", above + mass*tied)):
                for name, mask in (("recall", v), ("normal_fpr", n), ("invisible_fpr", i)):
                    actual = stats[method, 10, name][0][j]
                    if mask.any():
                        self.assertAlmostEqual(actual, alarm[mask].mean())
                    else:
                        self.assertTrue(np.isnan(actual))
        self.assertGreater(len(cuts), 1)

    def test_missing_normals_excludes_only_affected_draws(self):
        y, data = panel()
        w = np.ones((3, len(y)), int)
        w[1, y == "normal"] = 0
        rows, _ = r.estimate(y, data, w)
        self.assertEqual(rows[0]["recall_draws"], 2)
        self.assertEqual(rows[0]["auroc_draws"], 2)
        self.assertEqual(rows[0]["normal_auroc_draws"], 1)
        for row in rows[2:]:
            self.assertEqual(row["recall_draws"], 1)
            self.assertEqual(row["invisible_fpr_draws"], 1)

    def test_paired_differences_and_transitions(self):
        y, data = panel()
        w = r.product_counts(np.tile(np.arange(4), 4), 80)
        _, original = r.estimate(y, data, w)
        data["vis_score"][[10,13]] = [0,5]
        _, changed = r.estimate(y, data, w)
        chosen = {("m512", "original"):96, ("t320", "original"):384}
        stats = {r.f.key(a,p,s):original for a,p in chosen for s in r.f.START}
        stats["t320","original",384] = changed
        effects = list(r.contrasts(stats, chosen))
        review = {e["metric"]:e for e in effects if e["comparison"] == "selected_vs_selected"
                  and e["mode"] == "discrete" and e["target_pct"] == 10}
        self.assertEqual((review["recall"]["up"], review["recall"]["down"]), (1,1))
        self.assertEqual(review["triplet"]["delta"], .25)
        for e in effects:
            if e["mode"] in ("interpolated","rank") or e["common_reference"] is not None:
                self.assertIsNone(e["up"])
            if e["common_reference"] == 384:
                self.assertEqual((e["lo"],e["delta"],e["hi"]), (0,0,0))

    def test_synthetic_report_and_receipt_gate(self):
        # Isolate synthetic artifacts under a disposable, unique score directory.
        with TemporaryDirectory(dir=r.ROOT/"scores", prefix="fit-recall-test-") as tmp, \
                patch.object(r, "ROOT", Path(tmp)):
            scores = Path(tmp)/"scores"
            a, b, d = (scores/x for x in ("select","recheck","output"))
            a.mkdir(parents=True)
            b.mkdir()
            choice, accepted = a/"choices.json", b/"summary.json"
            decisions = [dict(arch=arch, phase=phase, minimum=192 if phase == "repeat" else 96)
                         for arch in r.f.ARCHES for phase in r.f.PHASES]
            keys = sorted({r.f.key(x["arch"],x["phase"],s)
                           for x in decisions for s in (*r.f.START,x["minimum"])})
            sources = {k:dict(label=r.f.plan("recheck", *k)["label"], stage="recheck",
                              checkpoint_sha256=str(i), run="run"+str(i), step=k[2])
                       for i,k in enumerate(keys)}
            r.new(choice, dict(decisions=decisions, needed=keys, version=r.f.VERSION,
                               select=r.LOCK["a6_select"], recheck=r.LOCK[r.PANEL],
                               evaluations={x["label"]:x["checkpoint_sha256"] for x in sources.values()}))
            r.new(a/"summary.json", dict(stage="select", version=r.f.VERSION,
                                        outputs={"choices.json":r.digest(choice)}))
            for name in ("sources", "recheck", "effects"):
                r.f.save(b, name, list(sources.values()))
            r.new(accepted, dict(stage="recheck", version=r.f.VERSION, choice=r.digest(choice),
                                 outputs={p.name:r.digest(p) for p in b.glob("*.csv")}))
            y, data = panel()
            rows = [dict(visibility=label,category=i%4) for i,label in enumerate(y)]
            def parse(directory, stage, arch, phase, step, locks, frozen):
                self.assertEqual((stage,frozen), ("recheck",choice))
                return {r.PANEL:data}, sources[arch,phase,step]
            args = ["test","--out",str(d),"--choice",str(choice),"--recheck",str(accepted)]
            with patch.object(sys,"argv",args), patch.object(r.f,"parse",side_effect=parse), \
                    patch.object(r.f,"manifest",return_value=(rows,r.LOCK[r.PANEL])), patch("builtins.print"):
                r.main()
            with (d/"points.csv").open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 8*len(keys))
            summary = r.read(d/"summary.json")
            self.assertEqual(summary["outputs"]["sources.csv"], r.digest(b/"sources.csv"))
            (b/"sources.csv").write_text("corrupted")
            with self.assertRaisesRegex(ValueError, "changed sources"):
                r.frozen(choice,accepted)
