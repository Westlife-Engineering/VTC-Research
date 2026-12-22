"""CPU tests for MMAD cohort identity, reference order, and strict parsing."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from . import data


def image(image_id, tasks, status="normal"):
    return {
        "id": image_id,
        "source": "VisA",
        "status": status,
        "questions": [{
            "id": f"{image_id}#q{index:03d}",
            "task": task,
            "original_task": task,
            "prompt": "Question: Is there a defect? \nA. No\nB. Yes\n",
            "options": ["No", "Yes"],
            "answer": "A",
        } for index, task in enumerate(tasks, 1)]
    }


class DataTest(unittest.TestCase):
    def test_reference_is_before_query(self):
        reference = Image.new("RGB", (2, 2), "white")
        query = Image.new("RGB", (2, 2), "black")
        prompt = "Question: Defect? \nA. Yes\nB. No\n"
        with_reference, = data.messages(True, reference, query, prompt)
        without, = data.messages(False, reference, query, prompt)
        content = with_reference["content"]
        self.assertEqual(with_reference["role"], "user")
        self.assertIs(content[3]["image"], reference)
        self.assertIs(content[5]["image"], query)
        self.assertEqual(without["content"], content[:2] + content[4:])
        self.assertEqual(content[-1]["text"], prompt)
        with self.assertRaisesRegex(ValueError, "reference"):
            data.messages(True, None, query, prompt)

    def test_parser_uses_last_standalone_uppercase_match(self):
        choices = ["yes", "no"]
        expectations = {
            None: None, "": None, "answer b": None, "A_B": None,
            "AA": None, "A": "A", "(B)": "B", "A then B": "B",
            "A then E": None, "F": None, "A. E. B": "B",
        }
        for raw, expected in expectations.items():
            with self.subTest(raw=raw):
                self.assertEqual(data.parse(raw, choices), expected)
        self.assertEqual(data.parse("A. D!", ["1", "2", "3", "4"]), "D")
        self.assertEqual(data.parse("E.", ["1", "2", "3", "4", "5"]), "E")

    def test_filter_preserves_original_qid_and_options(self):
        row = image("VisA/foo/test/bad/01.jpg",
                    ["Defect Description", data.TASKS[0], "Object Analysis", data.TASKS[2]],
                    "abnormal")
        kept = data.filter_questions(row)
        self.assertEqual(kept["questions"], [row["questions"][1], row["questions"][3]])
        self.assertEqual([q["id"].split("#")[-1] for q in kept["questions"]], ["q002", "q004"])
        self.assertIsNone(data.filter_questions(image("VisA/other", ["Object Analysis"])))

    def test_filter_rejects_cross_image_and_missing_ordinals(self):
        row = image("VisA/foo/test/bad/01.jpg", data.TASKS)
        row["questions"][1]["id"] = "VisA/foo/test/bad/02.jpg#q002"
        with self.assertRaisesRegex(ValueError, "order"):
            data.filter_questions(row)
        row["questions"][1]["id"] = f"{row['id']}#q003"
        with self.assertRaisesRegex(ValueError, "order"):
            data.filter_questions(row)

    def test_smoke_uses_first_eligible_abnormal_and_normal_in_source_order(self):
        bad_partial = image("VisA/partial", data.TASKS[:2], "abnormal")
        bad_first = image("VisA/bad-first", data.TASKS, "abnormal")
        good_first = image("VisA/good-first", data.TASKS[:1])
        bad_later = image("VisA/bad-later", data.TASKS, "abnormal")
        good_later = image("VisA/good-later", data.TASKS[:1])
        rows = [bad_partial, bad_first, good_first, bad_later, good_later]
        self.assertEqual(data.smoke_rows(rows, ["VisA"]), [bad_first, good_first])
        with self.assertRaisesRegex(ValueError, "strata"):
            data.smoke_rows([bad_partial, good_first], ["VisA"])

    def test_run_artifacts_cannot_be_replaced(self):
        with TemporaryDirectory() as directory:
            artifact = Path(directory) / "manifest.jsonl"
            data._write_immutable(artifact, b"first")
            data._write_immutable(artifact, b"first")
            with self.assertRaisesRegex(ValueError, "frozen"):
                data._write_immutable(artifact, b"changed")
            self.assertEqual(artifact.read_bytes(), b"first")


if __name__ == "__main__":
    unittest.main()
