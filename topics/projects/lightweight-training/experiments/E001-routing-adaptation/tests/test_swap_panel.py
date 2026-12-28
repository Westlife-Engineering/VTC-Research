"""CPU-only checks on the three authorized O5 parent manifests."""
from copy import deepcopy
from hashlib import sha256
import os
from pathlib import Path
import unittest

from lt import swap_panel as sp


class SwapPanel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(os.environ["LT_ROOT"])/"manifests"
        cls.rows = {k: sp.load(cls.root, k) for k in sp.INPUTS}

    def test_scope(self):
        with self.assertRaises(KeyError):
            sp.load(self.root, "unknown")
        with self.assertRaises(ValueError):
            sp.stem("unknown", False)
        with self.assertRaises(ValueError):
            sp.build(self.root.parent, self.root)

    def test_byte_locks_and_prompt(self):
        ids, prompts, parent_ids = set(), {}, set()
        for source, records in self.rows.items():
            for reverse in (False, True):
                rows = [sp.questions(r, source, reverse) for r in records]
                digest = sha256(sp.wire(rows)).hexdigest()
                self.assertEqual(digest, sp.OUTPUTS[sp.stem(source, reverse)+".jsonl"])
                for r, old in zip(rows, records, strict=True):
                    self.assertEqual(r["view_id"], old["view_id"])
                    self.assertEqual(r["support_view_ids"], old["support_view_ids"])
                    for field, q in r["questions"].items():
                        ids.add(q["question_id"])
                        parent_ids.add(q["parent_question_id"])
                        self.assertEqual(prompts.setdefault((field, reverse), q["prompt"]), q["prompt"])
                        self.assertEqual(q["option_ids"][q["answer"]], old["questions"][field]["semantic_answer"])
        self.assertEqual((len(ids), len(parent_ids), len(set(prompts.values()))), (3486, 1743, 6))
        self.assertTrue(ids.isdisjoint(parent_ids))

    def test_letter_reversal(self):
        for old in self.rows["dev1"]:
            copy = deepcopy(old)
            a, b = [sp.questions(old, "dev1", rev) for rev in (False, True)]
            self.assertEqual(old, copy)
            sp.check_pair(old, a, b)
            for field, size in (("vis", 2), ("type", 9), ("loc", 5)):
                qa, qb = (r["questions"][field] for r in (a, b))
                self.assertEqual(qa["target"]+qb["target"], size-1)
                fixed = old["visibility"] != "visible" and field != "vis"
                self.assertEqual(qa["target"] == qb["target"], fixed)
                if fixed:
                    self.assertEqual(qa["answer"], "E" if field == "type" else "C")

    def test_reject_drift(self):
        old = self.rows["dev1"][0]
        a, b = [sp.questions(old, "dev1", rev) for rev in (False, True)]
        for key in ("group_id", "image_sha256", "support_view_ids", "role"):
            with self.assertRaises(AssertionError):
                sp.check_pair(old, a, dict(b, **{key: "wrong"}))
        for key in ("parent_question_id", "target", "option_ids", "semantic_answer"):
            broken = deepcopy(b)
            q = broken["questions"]["type"]
            q[key] = {"option_ids": a["questions"]["type"]["option_ids"], "target": -1}.get(key, "wrong")
            with self.assertRaises(AssertionError):
                sp.check_pair(old, a, broken)


if __name__ == "__main__":
    unittest.main()
