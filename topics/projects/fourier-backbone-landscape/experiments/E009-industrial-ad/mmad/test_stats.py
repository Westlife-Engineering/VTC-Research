"""Synthetic checks of the frozen response and score contract."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from .stats import (
    ARM_NAMES, AVERAGE, SOURCES, TASKS, bootstrap_points, load_manifest,
    load_predictions, parse_fixed, parse_strict, score_tables, tokens, write_csvs, write_markdown,
)


def question(image_id, ordinal, task, answer):
    return dict(id=f"{image_id}#q{ordinal:03d}", task=task, answer=answer,
                options=["No.", "Yes.", "Unclear."])


def sample(source, filename, entries, category="bottle"):
    image_id = f"{source}/{category}/test/{filename}"
    return dict(
        id=image_id, source=source, category=category,
        status="normal" if "good" in filename else "abnormal",
        questions=[question(image_id, *item) for item in entries],
    )


def write_lines(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


class StatsTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="e009-mmad-stats-")
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.manifest_path = self.directory / "manifest.jsonl"
        self.images = []
        for source in SOURCES:
            self.images += [
                sample(source, "good/one.png", [(1, TASKS[0], "A")]),
                sample(source, "broken/one.png", [(1, TASKS[0], "B"), (3, TASKS[1], "C"),
                                                  (5, TASKS[2], "B")]),
                sample(source, "broken/two.png", [(1, TASKS[0], "B"), (5, TASKS[2], "B")]),
            ]
        write_lines(self.manifest_path, self.images)
        self.manifest = load_manifest(self.manifest_path, locked=False)

        for arm in ARM_NAMES:
            write_lines(self.directory / f"{arm}.jsonl", self.make_predictions(arm))

    def make_predictions(self, arm):
        for image in self.images:
            for q in image["questions"]:
                letter = q["answer"]
                if arm != "O-F" and (
                    (q["task"] == TASKS[0] and image["status"] == "abnormal")
                    or q["task"] == TASKS[2]
                ):
                    letter = "A"
                raw = f"Answer: {letter}." if arm == "O-F" else letter
                yield dict(id=q["id"], image_id=image["id"], raw_response=raw, parsed=letter)

    def test_e001_parser_last_match_and_strict(self):
        options = ["Yes.", "No.", "Unsure."]
        for raw, fixed, strict in (
            ("A then B.", "B", None), (" A ", "A", "A"), ("A, E", None, None),
            ("a", None, None), ("A_B", None, None), ("C", "C", "C"), (None, None, None),
        ):
            self.assertEqual(parse_fixed(raw, options), fixed)
            self.assertEqual(parse_strict(raw, options), strict)

    def test_unbalanced_balanced_detection_sensitivity_and_pair(self):
        predictions = load_predictions(self.manifest, self.directory)
        tables = score_tables(self.manifest, predictions, repetitions=31)
        first, o_f = (next(r for r in tables["main_results"] if r["arm"] == arm)
                      for arm in ("Z-F", "O-F"))
        self.assertEqual(first["detection_pct"], 50.)
        self.assertEqual(first["correct"], 8)
        self.assertEqual(first["questions"], 24)
        self.assertEqual(o_f["three_task_mean_pct"], 100.)
        self.assertEqual(tokens("C-S"), dict(reference_tokens=256, query_tokens=256, total_tokens=512))
        pair = next(r for r in tables["paired_comparison"]
                    if (r["candidate"], r["reference"], r["source"], r["parser"], r["task"])
                    == ("O-F", "Z-F", "ALL", "fixed", AVERAGE))
        self.assertAlmostEqual(pair["estimate"], 50.)
        self.assertEqual((pair["wrong_to_right"], pair["right_to_wrong"], pair["n"]), (16, 0, 24))
        self.assertAlmostEqual(pair["ci95_low"], 50.)
        self.assertEqual(pair["resamples"], 31)
        self.assertGreater(pair["valid_resamples"], 0)
        self.assertLess(pair["valid_resamples"], 31)
        strict = next(r for r in tables["task_results"] if r["arm"] == "O-F"
                      and r["task"] == AVERAGE and r["source"] == "ALL" and r["parser"] == "strict_letter")
        self.assertEqual((strict["estimate"], strict["invalid"]), (0., 24))
        write_csvs(self.directory, tables)
        write_markdown(self.directory, tables)
        self.assertIn("单字母敏感性", (self.directory / "tables.md").read_text())
        strict_main = next(r for r in tables["strict/main_results"] if r["arm"] == "O-F")
        self.assertEqual((strict_main["three_task_mean_pct"], strict_main["invalid"]), (0., 24))
        self.assertTrue((self.directory / "strict/main_results.csv").is_file())

    def test_bootstrap_keeps_questions_from_one_query_together(self):
        # In each source all localization questions on break/one match
        # its detection, while break/two fails both. Balanced detection is
        # (1 + localization) / 2 on every resample, after source averaging.
        for arm in ARM_NAMES:
            rows = list(self.make_predictions(arm))
            for row in rows:
                if "/broken/one" in row["image_id"] and row["id"].endswith(("#q001", "#q005")):
                    row.update(raw_response="B", parsed="B")
            write_lines(self.directory / f"{arm}.jsonl", rows)
        predictions = load_predictions(self.manifest, self.directory)
        draws = bootstrap_points(self.manifest, predictions, repetitions=64)
        np.testing.assert_allclose(draws[:, :, 0, 0, 0], (100 + draws[:, :, 2, 0, 0]) / 2)
        self.assertGreater(np.std(draws[1:, 0, 2, 0, 0]), 0)

    def test_missing_reordered_cross_image_and_wrong_parse(self):
        path = self.directory / "Z-V.jsonl"
        rows = list(self.make_predictions("Z-V"))
        write_lines(path, rows[1:])
        incomplete = load_predictions(self.manifest, self.directory)
        self.assertEqual(incomplete.coverage["Z-V"]["missing_ids"], [rows[0]["id"]])
        with self.assertRaisesRegex(ValueError, "Incomplete evidence"):
            score_tables(self.manifest, incomplete, repetitions=1)

        for wrong in ([rows[1], rows[0], *rows[2:]], [rows[0], *rows], [
            dict(rows[0], image_id=rows[-1]["image_id"]), *rows[1:]
        ]):
            write_lines(path, wrong)
            with self.assertRaisesRegex(ValueError, "out-of-order or image-misaligned"):
                load_predictions(self.manifest, self.directory)
        write_lines(path, [dict(rows[0], parsed="B"), *rows[1:]])
        with self.assertRaisesRegex(ValueError, "saved parse disagrees"):
            load_predictions(self.manifest, self.directory)

    def test_original_ordinals_with_gaps_preserved_and_unlocked_counts_rejected(self):
        self.assertEqual([int(item["id"][-3:]) for item in self.manifest.questions[:6]],
                         [1, 1, 3, 5, 1, 5])
        with self.assertRaisesRegex(ValueError, "locked MMAD"):
            load_manifest(self.manifest_path)
        self.images[1]["questions"][1]["id"] = self.images[1]["questions"][0]["id"]
        write_lines(self.manifest_path, self.images)
        with self.assertRaisesRegex(ValueError, "Invalid or duplicate question"):
            load_manifest(self.manifest_path)


if __name__ == "__main__":
    unittest.main()
