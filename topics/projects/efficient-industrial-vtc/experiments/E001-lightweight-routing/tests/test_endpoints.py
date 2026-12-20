import unittest

import numpy as np

from mmad import SOURCES, TASKS
from mmad.score import evaluate, parse_fixed
from ivt.endpoints import (against_evaluator, alarm_pairs, assemble, bootstrap, contrast_rows, detection, question_metadata,
                           strata_for)


class PairedQA(unittest.TestCase):
    def test_changing_yes_position_and_unasked(self):
        images = [dict(id=str(i),source="a",category="b",status="normal",
                       questions=[dict(id=str(i),task=TASKS[0],options=menu,answer="A")] if menu else [])
                  for i,menu in enumerate((["Yes.","No."],["No.", "Yes.", "Unknown."],
                                            ["No.", "Maybe.", "Yes."],[]))]
        responses = np.array([[0,-1], [1,2], [-1,2]])
        row, = alarm_pairs(images, [("last","full"),("last","div-8")], responses,
                           question_metadata(images), 211)
        self.assertEqual((row["n"],row["ref_yes"],row["cand_yes"]),(3,2,1))
        self.assertEqual((row["new_yes"],row["removed_yes"]),(1,2))
        self.assertAlmostEqual(row["delta_pp"], -100/3)

    def test_invalid_vs_uncertain(self):
        q = dict(options=["Yes.", "No.", "Unknown.", "Maybe."])
        meta = dict(slot=np.array([0]*6), questions=[q]*6)
        result = detection(np.arange(-2, 4), np.zeros(6, dtype=bool), meta)
        for kind in ("yes", "no", "maybe", "unknown", "invalid", "missing"):
            self.assertEqual(result["normal_" + kind], 1)


    def test_macro_pooled_and_unused_empty_cell(self):
        images = []
        for source in SOURCES:
            for j in range(12):
                positive = j % 3 == 2
                tasks = [TASKS[0], TASKS[5]] + (list(TASKS[1:5]) if positive else [TASKS[6]]*(1+j%2))
                images.append(dict(source=source, id=str(len(images)), category="abc" if j<6 else "def",
                                   reference_sha256=f"{source}/{j//2}", status="abnormal" if positive else "normal",
                                   questions=[dict(id=f"{source}/{j}/{i}", task=t, options=["No.","Yes."],
                                                   answer="B" if positive else "A") for i,t in enumerate(tasks)]))
        meta = question_metadata(images)
        names = [("last", "full"), ("last", "uniform-8"), ("last", "div-8")]
        rng = np.random.default_rng(4)
        pred = rng.integers(-1, 2, (len(meta["ids"]), len(names)))
        hits = pred == meta["y"][:, None]
        raw = assemble(images, meta, hits)
        draws = bootstrap(images, raw, 201)
        refs = bootstrap(images, raw, 201, grouped=True)
        changed = [dict(im) for im in images]
        changed[0]["reference_sha256"] = changed[-1]["reference_sha256"]
        with self.assertRaisesRegex(ValueError, "crosses"):
            bootstrap(changed, raw, 201, grouped=True)
        legacy = {name: {qid: ("!?" if i < 0 else "AB"[i]) for qid, i in zip(meta["ids"], pred[:,k])}
                  for k, (_, name) in enumerate(names)}
        result = evaluate(images, strata_for(images), legacy, "full", 201, 42)
        against_evaluator(result, names, draws, "last")
        rows = contrast_rows(names, meta, hits, raw, draws, refs)
        self.assertEqual(len(rows), 3*16)
        for r in rows:
            if r["endpoint"] == "Defect Localization + Object Analysis":
                self.assertEqual(r["n"], 0)
                self.assertNotIn("pct", r)
                self.assertIsNone(r["hi_pp"])
            if r["endpoint"] == "All Questions Correct":
                self.assertEqual(r["n"], len(images))
            if r["endpoint"] == "Average":
                self.assertEqual(r["n"], len(meta["ids"]))
        for col in range(len(names)):
            d = detection(pred[:, col], hits[:, col], meta)
            self.assertEqual((d["normal_n"],d["abnormal_n"]), (32,16))
        self.assertIsNone(parse_fixed("E", ["a","b"]))
        self.assertIsNone(parse_fixed("A or unknown C", ["a","b"]))
        self.assertEqual(parse_fixed("A. My final choice B", ["a","b"]), "B")
