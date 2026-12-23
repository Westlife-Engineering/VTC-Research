"""Toy forms only. No private pilot labels or images in the tests."""
from copy import deepcopy
from unittest import TestCase

import manual_kit as m


class ManualTests(TestCase):
    def setUp(self):
        self.s = dict(task="structure", options=["One", "Two"])
        self.r = dict(task="relation", options=["To the left", "No visible defect", "To the right"])
        self.roster = [dict(id="toy", jpeg="fixture", tasks=[self.s, self.r])]
        self.batch = m.sha(m.pack(m.manifest(self.roster)))
        self.returns = [dict(schema=m.SCHEMA, batch=self.batch, slot=c, independent=True,
                             reader="demo"+c, answers={"toy": dict(
                                 structure=self.ans("B", "structure", "structure"),
                                 relation=self.ans("C", "reference", "defect"))}) for c in "AB"]

    @staticmethod
    def ans(letter, *kinds):
        return dict(letter=letter, reason=None, boxes=[
            dict(kind=k, xyxy=[i, 0, 100, 1024]) for i, k in enumerate(kinds)])

    def test_deterministic_and_axis(self):
        d = dict(annotation_id="toy", axis="vertical", reference="the rounded end of the bristle base",
                 structure=dict(stem="What is the shape?", options=["Rounded", "Square"]))
        pair = m.candidate(d)
        d["structure"]["options"].reverse()
        self.assertEqual(pair, m.candidate(d))
        self.assertNotIn("rounded", pair[1]["stem"])
        self.assertEqual(set(pair[1]["options"]), {"No visible defect", "Above", "Below"})
        d["reference"] = "the upper woven band"
        self.assertIn("if several are visible", m.candidate(d)[1]["stem"])
        d["structure"]["options"].append("rounded")
        with self.assertRaises(ValueError):
            m.candidate(d)

    def test_no_automatic_truth(self):
        flags, _ = m.compare(self.roster, self.returns)
        self.assertEqual([x["status"] for x in flags], ["pending-region-review"] * 2)
        new = self.returns[-1]["answers"]["toy"]
        new.update(structure=dict(letter=None, reason="not_visible", boxes=[]),
                   relation=self.ans("B", "reference"))
        flags, counts = m.compare(self.roster, self.returns)
        self.assertEqual([x["status"] for x in flags], ["excluded-by-reviewer", "answer-disagreement"])
        self.assertEqual(flags[0]["exclusions"], {"B": "not_visible"})
        self.assertEqual(counts["relation"]["answer-disagreement"], 1)
        self.assertEqual(m.validate_answer(new["relation"], self.r), "No visible defect")

    def test_reject_unsafe_returns(self):
        for update in (dict(slot="A"), dict(batch="x"), dict(reader="DEMOa"),
                       dict(independent=1), dict(answers={}), dict(answers={"toy": {}})):
            new = deepcopy(self.returns)
            new[-1].update(update)
            with self.assertRaises(ValueError):
                m.compare(self.roster, new)
        with self.assertRaises(ValueError):
            m.compare(self.roster, self.returns[::-1])
        with self.assertRaises(ValueError):
            m.unique_items([("a", 1), ("a", 1)])

    def test_answer_checks(self):
        for a in (self.ans("D", "reference"), self.ans("C", "reference"), self.ans("C", "defect"),
                  self.ans("B", "reference", "defect"), self.ans("A", "reference", "defect", "reference"),
                  self.ans("B", "structure"), self.ans("B"), self.ans(None),
                  dict(letter="B", reason="options", boxes=[]), dict(letter=None, reason="?", boxes=[])):
            with self.assertRaises(ValueError):
                m.validate_answer(a, self.r)
        for coords in ([0, 0, 1, 1025], [-1, 0, 1, 2], [False, 0, 1, 2], [1, 1, 1, 2], [1, 1, 3, 0]):
            a = self.ans("B", "reference")
            a["boxes"][0]["xyxy"] = coords
            with self.assertRaises(ValueError):
                m.validate_answer(a, self.r)
        with self.assertRaises(ValueError):
            m.validate_answer(self.ans("A", *(["structure"] * 33)), self.s)

    def test_immutable_ids_and_text(self):
        for key in ("id", "jpeg", "tasks"):
            roster = deepcopy(self.roster)
            roster[0][key] = [] if key == "tasks" else "other"
            with self.assertRaises(ValueError):
                m.compare(roster, self.returns)
        self.assertEqual(m.TEMPLATE.read_text().count("__IVT_PAYLOAD__"), 1)
        self.assertIn("connect-src 'none'", m.TEMPLATE.read_text())
