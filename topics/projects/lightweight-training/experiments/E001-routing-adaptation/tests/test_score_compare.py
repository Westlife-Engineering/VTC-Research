"""Synthetic checks for paired comparisons, crossed weights and semantic margins."""
import csv
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from lt.score_compare import auc_replicates, comparisons, main, alarm_agreement
if __package__:
    from .test_score import view, predictions, pick, write
else:
    from test_score import view, predictions, pick, write


class CompareTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.rows = [view(0, "normal", 0), view(1, "invisible", 0),
                     view(2, "visible", 100), view(3, "visible", 4096)]

    def score(self, records, *args):
        manifest = write(self.root / "panel.jsonl", self.rows)
        pred = write(self.root / "answers.jsonl", records)
        out = self.root / "out"
        main(["--manifest", str(manifest), "--pred", str(pred), "--out", str(out),
              "--bootstrap", "64", *args])
        info = json.loads((out / "summary.json").read_text())
        tables = {}
        for file, digest in info["outputs"].items():
            path = out / file
            self.assertEqual(sha256(path.read_bytes()).hexdigest(), digest)
            with path.open() as stream:
                tables[path.stem] = list(csv.DictReader(stream))
        return info, tables

    def test_visibility_gate_changes_and_invalid(self):
        q=self.rows[2]['questions']
        a={v['question_id']:v for v in predictions([self.rows[2]])}
        b={v['question_id']:v for v in predictions([self.rows[2]])}
        vals=alarm_agreement(q,dict(a=a), True)
        self.assertAlmostEqual(vals['js'][0],0.)
        self.assertAlmostEqual(vals['conditional_ce'][0],sum(np.log(1+k/np.e) for k in (3,7))/2)
        for field in ('vis','loc','type'):
            r=b[q[field]['question_id']]
            r['logits'][-1]=1000
            r['pred']=q[field]['letters'][-1]
        self.assertTrue(alarm_agreement(q,dict(b=b),True)['wrong_gate'][0])
        b[q['type']['question_id']]['pred']='invalid'
        b[q['vis']['question_id']]['logits'][-1]=-1000
        vals=alarm_agreement(q,dict(a=a,b=b),True)
        self.assertGreater(vals['js'][1],.6)
        self.assertEqual(list(vals['unanimous']),[True,False])
        self.assertEqual(list(vals['correct_gate']),[True,False])
        self.assertEqual(list(vals['wrong_gate']),[False,False])
        self.assertEqual(vals['conditional_ce'][0],vals['conditional_ce'][1])

    def test_independent_checkpoints_and_exchange(self):
        a = predictions(self.rows, "A", "G")
        b = predictions(self.rows, "A", "P")
        c = predictions(self.rows, "G1", "G")
        d = predictions(self.rows, "P1", "P")
        e = predictions(self.rows, "G1", "P", kq=64)
        f = predictions(self.rows, "P1", "G")
        b[9]["pred"] = "A"
        c[13]["pred"] = "B"
        e[9]["pred"] = e[13]["pred"] = "I"
        info, tables = self.score(a + b + c + d + e + f,
                                  "--pair", "B", "A/G", "A/P",
                                  "--pair", "C", "G1/G", "P1/P",
                                  "--pair", "swap", "P1/G", "G1/P",
                                  "--interaction", "BC", "B", "C",
                                  "--interaction", "transfer", "swap", "C")
        self.assertEqual(len(info["arms"]), 6)
        filters = dict(mode="first", subset="visible", field="type", metric="accuracy")
        pair = pick(tables["paired"], **filters, pair="C")
        self.assertEqual((pair["rescued"], pair["lost"]), ("1", "0"))
        row = pick(tables["interaction"], **filters, contrast="BC")
        self.assertEqual(float(row["interaction"]), 1)
        self.assertEqual((row["flipped"], row["same_budget"]), ("True", "True"))
        row = pick(tables["interaction"], **filters, contrast="transfer")
        self.assertEqual(float(row["interaction"]), 1.5)
        self.assertEqual(row["same_budget"], "False")

    def test_semantic_margins_and_reordered_letters(self):
        q = self.rows[2]["questions"]["vis"]
        q.update(answer="B", target=1, option_ids={"A": "No", "B": "Yes"},
                 options={"A": "No", "B": "Yes"}, prompt="vis\nA. No\nB. Yes\nChoose one")
        a = predictions(self.rows)
        a[0]["logits"] = [0, 0]
        a[4]["logits"] = [2, 0]
        a[8]["logits"] = [0, 1]
        a[12]["logits"] = [0, 0]
        _, tables = self.score(a)
        for subset, expected in (("normal", .75), ("invisible", 0), ("both", .375)):
            row = pick(tables["arm"], mode="margin", field="vis", metric="auroc",
                       subset="visible_vs_" + subset)
            self.assertEqual(float(row["value"]), expected)

    def test_clustered_auroc_midrank(self):
        scores = [[3, 3], [3, 3], [1, 2], [2, 2]]
        means, reps = auc_replicates(scores, [True, False, True, False], ["a", "a", "b", "b"], 64, 42)
        np.testing.assert_equal(means, [.375, .5])
        self.assertEqual(set(reps[:, 0]), {0., .375, .5})
        self.assertEqual(set(reps[:, 1]), {.5})

    def test_recognition_alarm_decomposition(self):
        a = predictions(self.rows)
        # Predicted no-defect wins in both tasks, true classes rank first among concrete choices.
        a[9]["logits"][-1] = a[10]["logits"][-1] = 2
        a[9]["pred"], a[10]["pred"] = "I", "E"
        a[8]["pred"] = ""
        a[13]["logits"][0] = 2
        _, tables = self.score(a)
        values = {r["metric"]: float(r["value"]) for r in tables["arm"]
                  if r["mode"] == "decomposition" and r["subset"] == "visible" and r["field"] == "type_loc"}
        self.assertEqual(sum(values.values()), 1.)
        self.assertEqual((values["missed_yes"], values["recognized_invalid"]), (.5, .5))
        both = pick(tables["arm"], mode="constrained", field="type_loc", metric="specific_top1", subset="visible")
        self.assertEqual(float(both["value"]), .5)

    def test_invalid_comparison_or_option_order(self):
        keys = [("A", "P"), ("A", "G")]
        pair = ("B", "A/G", "A/P")
        for pairs, diffs in (([pair, pair], []), ([("C", "G1/G", "P1/P")], []),
                             ([pair], [("BC", "B", "C")])):
            with self.assertRaises(ValueError):
                comparisons(keys, pairs, diffs)
        records = predictions(self.rows)
        records[0]["option_order"] = ["No", "Yes"]
        with self.assertRaisesRegex(ValueError, "option order"):
            self.score(records)


if __name__ == "__main__":
    unittest.main()
