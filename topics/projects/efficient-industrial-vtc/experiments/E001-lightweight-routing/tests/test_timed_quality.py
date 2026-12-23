"""Cover the timing-to-quality join, strict scoring, and the Full alias."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from PIL import Image

from ivt.route import Arm, reshape
from ivt.spec import RUNS, put, sha
from real_eval.paired import Reading
from real_eval.timed_quality import (
    GEOMETRY, agreement, equivalent_resize, load_timing, quality_summary, timing_receipt,
)


def reading(response, score, **extra):
    geometry = {field: "shape" for field in GEOMETRY}
    row = dict(geometry, kind="binary", nt=2, raw_response=response, s=score,
               generated_ids=[1, 2], stop="eos", first_hash="first", option_logits=[score, 0])
    return Reading.from_row(dict(row, **extra), threshold=0.5)


def question(piece, visibility, truth):
    return SimpleNamespace(kind="binary", category="cat", piece=piece, visibility=visibility, truth=truth)


class TimedQualityTests(unittest.TestCase):
    def test_answer_mismatch_can_preserve_correctness(self):
        questions = {"a": question("piece", "visible", "Yes")}
        a = {"a": reading("Yes", 0.6)}
        b = {"a": reading("yes\n", 0.5, generated_ids=[3, 2], first_hash="alternate")}
        observed = agreement(a, b, questions)
        self.assertEqual(observed["raw_response_mismatch"], 1)
        self.assertEqual(observed["generated_ids_mismatch"], 1)
        self.assertEqual(observed["first_hash_mismatch"], 1)
        self.assertEqual(observed["generated_label_mismatch"], 0)
        self.assertEqual(observed["generated_correctness_mismatch"], 0)
        self.assertEqual(observed["common_correctness_mismatch"], 1)
        self.assertFalse(equivalent_resize([observed], 672, {"a"}))

    def test_normal_visible_slices_and_common_threshold(self):
        questions = {"a": question("piece1", "visible", "Yes"),
                     "b": question("piece2", "normal", "No"),
                     "c": question("piece3", "normal", "No")}
        full = {"a": reading("Yes.", 0.6), "b": reading("No", 0.5), "c": reading("No", 0.5)}
        candidate = {"a": reading("YES", 0.5), "b": reading("Yes.", 0.51)}
        observed = quality_summary(full, candidate, questions)
        strict = observed["binary"]["generated"]
        common = observed["binary"]["common"]
        self.assertEqual(strict["paired"]["n"], 2)
        self.assertEqual(strict["paired"]["wrong_to_right"], 1)
        self.assertEqual(strict["paired"]["right_to_wrong"], 1)
        self.assertEqual(strict["full"]["invalid_positive"], 1)
        self.assertEqual(strict["candidate"]["invalid_negative"], 1)
        self.assertEqual(strict["candidate"]["fp"], 0)
        self.assertEqual(common["full"]["tn"], 1)
        self.assertEqual(common["candidate"]["fn"], 1)
        self.assertEqual(common["candidate"]["fp"], 1)
        self.assertEqual(observed["all-visible"]["generated"]["candidate"]["accuracy"], 1.0)
        self.assertEqual(observed["all-normal"]["generated"]["candidate"]["accuracy"], 0.0)

    def test_resize_requires_same_input_readout_and_two_directions(self):
        questions = {"a": question("piece", "visible", "Yes")}
        a = {"a": reading("Yes", 0.6, route={"bank_sha": "locked-bank"})}
        b = {"a": reading("Yes", 0.6, trace={"bank_sha": "locked-bank"})}
        c = {"a": reading("Yes", 0.6, trace={"bank_sha": "other-bank"}, grid="other-grid")}
        verified = agreement(a, b, questions)
        failed = agreement(a, c, questions)
        self.assertEqual(failed["geometry_fields"], {"grid": 1, "bank_sha": 1})
        self.assertTrue(equivalent_resize([verified, verified], 672, {"a"}))
        self.assertFalse(equivalent_resize([verified, failed], 672, {"a"}))
        self.assertFalse(equivalent_resize([verified], 672, set()))
        self.assertFalse(equivalent_resize([verified], 1024, {"a"}))
        with Image.new("RGB", (1024, 1024)) as image:
            image.putpixel((512, 512), (255, 128, 64))
            full = reshape(image, Arm("full"), 672)
            resized = reshape(image, Arm("resize", scale=1.0), 672)
            self.assertEqual((full.size, full.tobytes()), (resized.size, resized.tobytes()))

    def test_fails_on_summary_or_health_evidence_digest_mismatch(self):
        with TemporaryDirectory(dir=RUNS / "tmp") as tmp:
            source = Path(tmp) / "summary.json"
            put(source, {"pair_groups": []})
            with self.assertRaisesRegex(ValueError, "summary SHA-256"):
                load_timing([(source, "0" * 64)], None, "main", 672)
            output = Path(tmp) / "job" / "output"
            output.mkdir(parents=True)
            summary = {"files": {"timing.jsonl.gz": "ignored", "natural-first-bf16.bin.gz": "ignored"}}
            paths = [output.parent / "request.json",
                     *(output / name for name in ("protocol.json", "summary.json", "health-0.json", *summary["files"]))]
            files = {}
            for path in paths:
                path.write_text("sealed\n")
                files[str(path.relative_to(output.parent))] = [path.stat().st_size, sha(path)]
            put(output.parent / "exit.json", dict(rc=0, conflict=False, run_id="job", files=files))
            self.assertEqual(timing_receipt(output, summary)["run_id"], "job")
            (output / "health-0.json").write_text("update\n")
            with self.assertRaisesRegex(ValueError, "health-0"):
                timing_receipt(output, summary)


if __name__ == "__main__":
    unittest.main()
