"""Synthetic A6 checks. No evaluation data, train catalog or archives needed."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from lt import selection_data as sd


class SelectionTest(unittest.TestCase):
    def test_train_only(self):
        self.assertEqual(set(sd.LOCKS), set(sd.base.TRAIN) | set(sd.A2) | set(sd.EXTRA))
        for name, h in sd.LOCKS.items():
            self.assertNotRegex(name, "dev|cal|confirm|held")
            self.assertRegex(h, "^[a-f0-9]{64}$")
        with patch.object(sd.base, "pool", side_effect=RuntimeError) as pool:
            with patch.object(sd, "verify"), self.assertRaises(RuntimeError):
                sd.eligible({})
            self.assertEqual(pool.call_args.args[0], {"dev1": (), "dev2": ()})

    def test_duplicate_sibling(self):
        fields = ("view_id", "source_sha256", "rgb_sha256")
        groups = {g: {c: {k: f"{g}{c}{k}" for k in fields} for c in "12"} for g in "ab"}
        self.assertEqual(sd.ownership(groups), dict.fromkeys(fields, 4))
        for field in fields:
            changed = deepcopy(groups)
            changed["b"]["2"][field] = groups["a"]["1"][field]
            with self.assertRaises(ValueError):
                sd.ownership(changed)

    @staticmethod
    def pool():
        left = {}
        # Eight products have no remaining invisible views. Others have three per lane.
        for cat in range(24):
            for state, count in (("normal", 24), ("visible", 24), ("invisible", 18 if cat >= 8 else 0)):
                for j in range(count):
                    gid = f"{cat}/{state}/{j}"
                    left[gid] = {cam: dict(group_id=gid, view_id=gid+cam, category=str(cat), camera=cam,
                                          mask_pixels=10 if state == "visible" else 0, visibility=state)
                                 for cam in ("C1", "C2")}
        return left

    @staticmethod
    def panels():
        with patch.object(sd.base, "labels", return_value=("OK", "none", [], None)):
            lanes, skipped = sd.lanes(SelectionTest.pool())
            assert not skipped
            return [sd.schedule(lanes[i::2], name) for i, name in enumerate(sd.NAMES)]

    def test_balanced_rotation(self):
        first, second = self.panels()
        self.assertEqual([first, second], self.panels())
        self.assertEqual(len({r["group_id"] for r, _ in first+second}), 2*sd.N)
        for panel in (first, second):
            for lane in range(3):
                rows = [row for row, _ in panel[lane::3]]
                self.assertEqual(Counter(r["category"] for r in rows), {str(i): 8 for i in range(24)})
                self.assertEqual(Counter(r["visibility"] for r in rows),
                                 dict(normal=48, visible=96, invisible=48))
            for j in range(0, sd.N, 4):
                self.assertEqual(Counter(r["visibility"] for r, _ in panel[j:j+4]),
                                 dict(normal=1, visible=2, invisible=1))

    def test_prompt_and_answers(self):
        from lt.data_build import NONE, STEMS

        def as_row(row, *args):
            code, loc = ("PS", "upper-right") if row["visibility"] == "visible" else (NONE, NONE)
            return dict(row, code=code, loc=loc, questions={}, role="train")

        with patch.object(sd.base, "make_row", side_effect=as_row):
            rows = sd.build(self.panels()[0], {}, {})
        sd.base.validate_rows(rows)
        for row in rows:
            for field, question in row["questions"].items():
                self.assertEqual(question["prompt"].splitlines()[0], STEMS["train"][field])
                self.assertEqual(question["option_ids"][question["answer"]], question["semantic_answer"])
                self.assertEqual(question["question_id"], sd.key("v1", row["view_id"], field))

    def test_release_will_not_replace(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            target = root/"a6_recheck.jsonl"
            target.write_bytes(b"unchanged")
            with self.assertRaises(ValueError):
                sd.publish(root, dict.fromkeys(sd.NAMES, b"new"))
            self.assertFalse((root/"a6_select.jsonl").exists())
            self.assertEqual(target.read_bytes(), b"unchanged")


if __name__ == "__main__":
    unittest.main()
