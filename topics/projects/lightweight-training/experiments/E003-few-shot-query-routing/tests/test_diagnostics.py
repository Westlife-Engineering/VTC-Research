import copy
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
from PIL import Image

import diagnostics


class DiagnosticsTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        archive = root / "pixels.zip"
        self.path = root / "dev1-masks.jsonl"
        self.rows, self.records = [], []
        with ZipFile(archive, "w") as output:
            for gid, state in (("micro<&", "visible"), ("large", "visible"), ("normal", "normal"),
                               ("unseen", "invisible")):
                pixel_count, digest, quadrant = 0, "", None
                loc = "no-visible-defect"
                if state == "visible":
                    pixels = np.zeros((1024, 1024), dtype=np.uint8)
                    if gid == "large":
                        pixels[0:50, 960:1020] = 255
                        pixels[960, 960:970] = 255
                        counts = [0, 3000, 0, 10]
                        loc = "upper-right"
                    else:
                        pixels[64, 64:67] = 255
                        pixels[512, 512:514] = 255
                        counts = [3, 0, 0, 2]
                        loc = "upper-left"
                    pixel_count = sum(counts)
                    quadrant = counts
                    with BytesIO() as stream:
                        Image.fromarray(pixels).save(stream, format="PNG")
                        blob = stream.getvalue()
                    member = f"mask-{len(self.records)}.png"
                    output.writestr(member, blob)
                    digest = sha256(blob).hexdigest()
                    self.records.append(dict(group_id=gid, view_id=gid + "-1", mask_sha256=digest,
                                             mask_pixels=pixel_count,
                                             mask_uri=f"zip://{archive}!{member}#{digest}"))
                questions = {}
                for field, options, truth in (
                    ("vis", {"A": "No", "B": "Yes"}, "Yes" if state == "visible" else "No"),
                    ("type", {"A": "no-visible-defect", "B": "SCR", "C": "WRONG"},
                     "SCR" if state == "visible" else "no-visible-defect"),
                    ("loc", {"A": "no-visible-defect", "B": "upper-left", "C": "upper-right"}, loc),
                ):
                    answer = next(letter for letter, value in options.items() if value == truth)
                    questions[field] = dict(question_id=f"{gid}-{field}", option_ids=options,
                                            answer=answer, target=list(options).index(answer),
                                            semantic_answer=truth)
                self.rows.append(dict(role="design", visibility=state, group_id=gid, view_id=gid + "-1",
                                      mask_sha256=digest, mask_pixels=pixel_count, quadrant_counts=quadrant,
                                      questions=questions))
        self.write_mask_manifest()
        self.selections = {
            "Wide < A": {"micro<&": [0, 31], "large": [15, 16], "normal": [17, 34], "unseen": [1, 33]},
            "R2": {"micro<&": [17, 31], "large": [15, 255], "normal": [0, 17], "unseen": [1, 33]},
        }
        letters = {
            "Wide < A": {"micro<&": "ABA", "large": "BBB", "normal": "AAA", "unseen": "AAA"},
            "R2": {"micro<&": "BCB", "large": "BBB", "normal": "BAA", "unseen": "AAA"},
        }
        self.preds = {}
        for name, by_group in self.selections.items():
            self.preds[name] = {}
            for row in self.rows:
                gid = row["group_id"]
                for (field, q), pred in zip(row["questions"].items(), letters[name][gid], strict=True):
                    qid = q["question_id"]
                    self.preds[name][qid] = dict(question_id=qid, route=name, field=field,
                                                 group_id=gid, view_id=row["view_id"],
                                                 kq=len(by_group[gid]), target=q["target"], pred=pred)
        self.pair = [("Wide < A", "R2")]

    def write_mask_manifest(self):
        self.path.write_text("".join(json.dumps(record) + "\n" for record in self.records[::-1]))

    def report(self):
        return diagnostics.summarize(self.rows, self.selections, self.pair, self.preds, self.path)

    def test_coverage_answers_and_quadrant_use_same_image(self):
        report = self.report()
        json.dumps(report, allow_nan=False)
        self.assertEqual(report["mask_manifest"]["visible_rows"], 2)
        base, other = report["arms"]["Wide < A"], report["arms"]["R2"]
        self.assertEqual(base["coverage"]["visible"]["covered_images"]["rate"], 0.5)
        self.assertEqual(other["coverage"]["visible"]["covered_images"]["rate"], 1.0)
        self.assertEqual(other["coverage"]["tiny"]["cell_recall"]["pooled"]["rate"], 0.5)
        self.assertEqual(other["coverage"]["tiny"]["pixel_recall"]["pooled"]["rate"], 0.6)
        self.assertEqual(other["coverage"]["tiny"]["main_quadrant_pixels"]["pooled"]["rate"], 1.0)
        self.assertEqual(base["boundary_slots"]["normal"]["rate"], 0.0)
        self.assertEqual(other["boundary_slots"]["normal"]["rate"], 0.5)
        pair = report["pairs"][0]
        first = pair["mask_hit_transitions"]["tiny"]["01"]
        self.assertEqual(first["n"], 1)
        self.assertEqual(first["fields"]["vis"]["rescued"], 1)
        self.assertEqual(first["fields"]["loc"]["rescued"], 1)
        self.assertEqual(first["fields"]["loc"]["negative_to_specific"], 1)
        self.assertEqual(first["fields"]["type"]["lost"], 1)
        both = pair["mask_hit_transitions"]["visible"]["11"]
        self.assertEqual(both["n"], 1)
        self.assertEqual(both["covered_at_both_still_wrong"]["loc"], 1)
        case, large = pair["cases"][:2]
        self.assertEqual(case["main_quadrant"], "upper-left")
        self.assertEqual(case["mask_pixels_in_entered_cells"], 3)
        self.assertEqual(case["mask_pixels_in_dropped_cells"], 0)
        self.assertEqual(large["main_quadrant"], "upper-right")
        self.assertEqual(pair["no_visible_defect_alarms_by_boundary"]["normal"]["increased"]["alarm_gained"], 1)

    def test_svg_uses_raster_only_and_escapes_labels(self):
        rendered = diagnostics.selection_svg(self.report(), self.selections, ["micro<&", "normal"])
        root = ElementTree.fromstring(rendered)
        namespace = {"svg": "http://www.w3.org/2000/svg"}
        self.assertFalse(root.findall(".//svg:image", namespace))
        self.assertIn("micro&lt;&amp;", rendered)
        self.assertIn("Wide &lt; A", rendered)
        grid_groups = [group for group in root.findall(".//svg:g", namespace) if "data-arm" in group.attrib]
        self.assertEqual(len(grid_groups), 4)
        for group in grid_groups:
            self.assertEqual(len(group.findall("svg:rect", namespace)), 256 + 2)
        self.assertIn("1 selected mask cells out of 2", rendered)

    def test_validates_selection_prediction_and_mask_before_reading_pixels(self):
        with patch.object(diagnostics, "read_member") as read:
            preds = copy.deepcopy(self.preds)
            preds["R2"]["micro<&-loc"]["view_id"] = "another-view"
            with self.assertRaisesRegex(ValueError, "prediction or budget"):
                diagnostics.summarize(self.rows, self.selections, self.pair, preds, self.path)
            self.selections["R2"]["large"] = [255, 15]
            with self.assertRaisesRegex(ValueError, "invalid original raster"):
                self.report()
            self.selections["R2"]["large"] = [15, 255]
            self.records[0]["view_id"] = "another-view"
            self.write_mask_manifest()
            with self.assertRaisesRegex(ValueError, "locked mask identity"):
                self.report()
            read.assert_not_called()

    def test_same_budget_required_before_loading_masks(self):
        for gid, cells in self.selections["R2"].items():
            next_cell = next(i for i in range(256) if i not in cells)
            cells[:] = sorted([*cells, next_cell])
            for field in ("vis", "type", "loc"):
                self.preds["R2"][f"{gid}-{field}"]["kq"] += 1
        with patch.object(diagnostics, "read_member") as read:
            with self.assertRaisesRegex(ValueError, "same budget"):
                self.report()
            read.assert_not_called()

    def test_digest_verified_by_mask_reader(self):
        normal = self.records[0]
        other = self.records[1]
        archive_uri = normal["mask_uri"].split("!", 1)[0]
        member = other["mask_uri"].split("!", 1)[-1].split("#", 1)[0]
        normal["mask_uri"] = f'{archive_uri}!{member}#{normal["mask_sha256"]}'
        self.write_mask_manifest()
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            self.report()
