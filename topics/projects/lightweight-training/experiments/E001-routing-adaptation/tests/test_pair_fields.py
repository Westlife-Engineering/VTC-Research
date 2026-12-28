"""CPU-only, using the immutable pair_train manifest. No developer or evaluation cohorts."""
from collections import Counter
from copy import deepcopy
import os
from pathlib import Path
import unittest

from lt.data import load_rows
from lt.data_build import NONE
from lt.pair_fields import (FIELDS, LOCK, SIDES, _facts, audit, examples, fingerprint, identity,
                            pair_aux_fields, pair_fields)


class PairFieldsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src = load_rows(Path(os.environ["LT_ROOT"])/"manifests/pair_train.jsonl")
        cls.strict = pair_fields(cls.src)
        cls.masked = pair_fields(cls.src, "masked")

    def test_lock_and_counts(self):
        self.assertEqual(fingerprint(self.src), LOCK)
        self.assertEqual(len(self.src), 768)
        with self.assertRaises(ValueError):
            pair_fields(self.src[:8])
        with self.assertRaises(ValueError):
            pair_fields(self.src, "guessed")
        with self.assertRaises(ValueError):
            pair_fields(self.src[::-1])
        for rows, n, questions, expected in [
            (self.strict, 592, 3552, "94556914c96cab477d477281c7b5388c7ae7255c60591bf34d0ea051dfcab95c"),
            (self.masked, 768, 4584, "77d367db7c37e3c54e04c680405480ec56a64640903c54f755b7a7d98bc03015"),
        ]:
            self.assertEqual((len(rows), identity(rows)["questions"]), (n, questions))
            self.assertEqual(identity(rows)["sha256"], expected)
            self.assertEqual(Counter(p["relation"] for p in rows), {"stable":n//2, "change":n//2})

    def test_truths_and_legacy_questions(self):
        src = {p["group_id"]:p for p in self.src}
        strict = {p["group_id"]:p for p in self.strict}
        for p in self.masked:
            for side in SIDES:
                r = p[side]
                q = r["questions"]
                self.assertEqual(q["vis"], src[p["group_id"]][side]["questions"]["vis"])
                self.assertEqual(q["type"]["semantic_answer"], r["code"])
                if r["visibility"] != "visible":
                    self.assertEqual((r["loc"],r["code"]), (NONE,NONE))
                if r["loc"] is None:
                    self.assertNotIn("loc",q)
                    self.assertNotIn(p["group_id"],strict)
                    self.assertEqual(r["visibility"], "visible")
                else:
                    self.assertEqual(r["loc"],q["loc"]["semantic_answer"])
                if p["group_id"] in strict:
                    self.assertEqual(r, strict[p["group_id"]][side])

    def test_exposures(self):
        for rows, count in [(self.masked,336), (self.strict,296)]:
            self.assertEqual(audit(rows)["change_aux_pairs"]["loc"],count)
            for i in range(0,len(rows),8):
                batch = rows[i:i+8]
                valid = pair_aux_fields(batch)
                usage = []
                for wrong in (False,True):
                    seen = []
                    for left,right in examples(batch,wrong):
                        change = left["visibility"] != "normal"
                        self.assertEqual(change and wrong, left["group_id"] != right["group_id"])
                        for f in valid[left["group_id"]]:
                            self.assertEqual(left["questions"][f]["prompt"], right["questions"][f]["prompt"])
                            seen.extend((f,r["view_id"]) for r in (left,right))
                    usage.append(Counter(seen))
                self.assertEqual(usage[0], usage[1])
                if rows is self.strict:
                    self.assertTrue(all(v == FIELDS for v in valid.values()))

    def test_invalid_inputs(self):
        views = [v for p in self.masked for v in (p["left"],p["right"])]
        absent = next(v for v in views if v["loc"] is None)
        invisible = next(v for v in views if v["visibility"] == "invisible")
        normal = next(v for v in views if v["visibility"] == "normal")
        for bad in (dict(absent,loc="upper-left"),dict(absent,code=NONE),
                    dict(invisible,positive_sibling=absent["view_id"] if absent["group_id"] !=
                         invisible["group_id"] else "wrong"),
                    dict(normal,mask_pixels=1),dict(normal,role="design")):
            with self.assertRaises(ValueError):
                _facts(bad)
        with self.assertRaises(ValueError):
            list(examples(self.strict[1:9]))
        batch = deepcopy(self.strict[:8])
        p = next(r for r in batch if r["relation"]=="change")
        p["permuted_group_id"] = p["group_id"]
        with self.assertRaises(ValueError):
            list(examples(batch,True))
