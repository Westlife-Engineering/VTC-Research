from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from PIL import Image

from diagnostics.cohort import (_capacity, _pick_pairs, _read_catalog, materialize,
                                select_cohorts)


def row(category, state, item, camera, *, role="design", pixels=1):
    code = "HS" if state == "visible" else "OK"
    group = f"{category}/{role}/{state}/{item}"
    view = f"{group}/{camera}.jpg"
    return dict(category=category, object_id=group, group_id=group, view_id=view, image_member=view,
                visibility=state, visibility_evidence="fixture", object_defect_code=code,
                official_view_code=code, camera=camera, role=role,
                mask_pixels=pixels if state == "visible" else None,
                defect_type="scratch" if state == "visible" else None)


def dump(path, rows):
    path.write_text("".join(json.dumps(value) + "\n" for value in rows), encoding="utf-8")


def load(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def jpeg_payload(v):
    out = BytesIO()
    Image.new("RGB", (1024, 1024), (v, v, v)).save(out, format="JPEG")
    return out.getvalue()


class CohortTests(unittest.TestCase):
    def test_matching_preserves_feasible_count_and_avoids_s0(self):
        first = row("part", "visible", 1, "C1")
        second = row("part", "visible", 2, "C1")
        third = row("part", "visible", 3, "C1")
        normal1 = row("part", "normal", 1, "C1")
        normal2 = row("part", "normal", 2, "C1")
        pairs = [(first, normal1), (first, normal2), (second, normal1), (third, normal2)]
        self.assertEqual(_capacity(pairs, 3), 2)
        chosen = _pick_pairs(pairs, 2, seed=42, s0_groups={third["group_id"]})
        self.assertCountEqual(chosen, [(first, normal2), (second, normal1)])

    def test_cohort_sizes_groups_and_roles(self):
        views = {}
        avoid = set()
        for i in range(24):
            cat = f"part-{i}"
            for j, camera in enumerate(("C1", "C2", "C3", "C4", "C5")):
                for state in ("visible", "normal"):
                    source = row(cat, state, j, camera, pixels=1 if j % 2 else 4000)
                    views[source["view_id"]] = source
                    if j == 4:
                        avoid.add(source["group_id"])
                for idx in range(2):
                    source = row(cat, "normal", 2 * j + idx, camera, role="calibration")
                    views[source["view_id"]] = source
        design, quick, manual, calibration, summary = select_cohorts(views, avoid)
        self.assertEqual((len(design), len(quick), len(manual), len(calibration)), (96, 4, 16, 240))
        self.assertFalse({r["group_id"] for pair in design for r in pair} & avoid)
        self.assertEqual(len({r["group_id"] for pair in design for r in pair}), 192)
        self.assertEqual(len({r["group_id"] for pair in manual for r in pair}), 32)
        self.assertEqual(len({pair[0]["category"] for pair in quick}), 4)
        for positive, negative in design:
            self.assertEqual((positive["category"], positive["camera"]), (negative["category"], negative["camera"]))
        for detail in summary.values():
            self.assertEqual(detail["design_visible_area_counts"], {"larger": 2, "tiny": 2})

    def test_catalog_ignores_unscoped_rows_and_checks_source_membership(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            design = dict(row("part", "visible", 1, "C1"), source_sha256="design", rgb_sha256="design-rgb")
            calibration = dict(row("part", "normal", 2, "C1", role="calibration"),
                               source_sha256="calibration", rgb_sha256="calibration-rgb")
            first, second = root / "design.jsonl", root / "calibration.jsonl"
            dump(first, [{"role": "confirmation"}, {"role": "held-out"}, design])
            dump(second, [calibration])
            self.assertEqual(set(_read_catalog([first, second])), {design["view_id"], calibration["view_id"]})
            dump(second, [dict(calibration, source_sha256="design")])
            with self.assertRaisesRegex(ValueError, "incompatible audited membership"):
                _read_catalog([first, second])

    def test_materialize_keeps_exact_bytes_and_only_exposes_prompt_and_image(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            native_archive = root / "example.zip"
            visible = row("part", "visible", 1, "C1")
            normal = row("part", "normal", 2, "C1")
            calibration = row("part", "normal", 3, "C1", role="calibration")
            mask = Image.new("L", (1024, 1024), 0)
            mask.putpixel((720, 100), 1)
            out = BytesIO()
            mask.save(out, format="PNG")
            raw_mask = out.getvalue()
            payloads = {}
            with ZipFile(native_archive, "w") as archive:
                for i, source in enumerate((visible, normal, calibration)):
                    payload = jpeg_payload(20 * (i + 1))
                    payloads[source["view_id"]] = payload
                    with Image.open(BytesIO(payload)) as image:
                        rgb_sha = sha256(b"1024x1024\n" + image.convert("RGB").tobytes()).hexdigest()
                    source.update(archive_path=str(native_archive), source_sha256=sha256(payload).hexdigest(),
                                  rgb_sha256=rgb_sha, mask_member=None, mask_sha256=None)
                    archive.writestr(source["image_member"], payload)
                visible.update(mask_member="defect.png", mask_sha256=sha256(raw_mask).hexdigest())
                archive.writestr(visible["mask_member"], raw_mask)
            views = {r["view_id"]: r for r in (visible, normal, calibration)}
            pair = (visible, normal)
            selected = ([pair], [pair], [pair], [calibration], {})
            output = root / "run"
            output.mkdir()
            with patch("diagnostics.cohort.select_cohorts", return_value=selected):
                summary = materialize(output, views, {visible["group_id"]}, {})
            for image in load(output / "design_images.jsonl"):
                self.assertEqual((output / image["native_image"]).read_bytes(), payloads[image["view_id"]])
                self.assertNotIn("part", image["native_image"])
                if image["visibility"] == "visible":
                    self.assertEqual((output / image["native_mask"]).read_bytes(), raw_mask)
                    self.assertEqual(image["quadrant_mask_pixels"]["upper-right"], 1)
            questions = load(output / "questions.jsonl")
            self.assertEqual(len(questions), 6)
            self.assertEqual(len(load(output / "controls.jsonl")), 16)
            requests = load(output / "model_requests.jsonl")
            self.assertTrue(all(set(r) == {"question_id", "kind", "prompt", "native_image"} for r in requests))
            self.assertEqual(len(load(output / "calibration_requests.jsonl")), 3)
            self.assertEqual(summary["overlap_groups"]["design_s0"], [visible["group_id"]])
            self.assertEqual(summary["manual_status"], "pending-blind-annotation")
            self.assertTrue(all(set(r) == {"annotation_id", "native_image"}
                                for r in load(output / "manual_requests.jsonl")))
            self.assertTrue(all(r["review_status"] == "pending" for r in load(output / "manual_pending.jsonl")))
