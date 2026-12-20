from collections import Counter
import hashlib
from io import BytesIO
import json
import unittest

from PIL import Image

from realiad.audit import annotations, inspect_mask
from realiad.freeze import assign_roles, group_duplicates, review_samples


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def png(image):
    with BytesIO() as stream:
        image.save(stream, format="PNG")
        return stream.getvalue()


def sample(folder="HS", code="QS"):
    return json.dumps({
        "meta": {"prefix": "fire_hood/", "normal_class": "OK", "pre_transform": False},
        "train": [],
        "test": [
            {"category": "fire_hood", "anomaly_class": code if i == 5 else "OK",
             "image_path": f"NG/{folder}/S0132/fire_hood_0132_NG_{code}_C{i}_20230928162118.jpg",
             "mask_path": f"NG/{folder}/S0132/fire_hood_0132_NG_{code}_C{i}_20230928162118.png"
                          if i == 5 else None}
            for i in range(1, 6)
        ],
    }).encode()


class RealIADTest(unittest.TestCase):
    def test_official_grayscale_rule_preserves_low_intensity_foreground(self):
        image = Image.new("L", (1024, 1024))
        for x, value in enumerate((1, 127, 128, 255)):
            image.putpixel((x, 10), value)
        inspected = inspect_mask(png(image))
        self.assertEqual(inspected["mask_pixels"], 4)
        self.assertEqual(inspected["mask_pixels_at_least_128"], 2)
        self.assertEqual(inspected["mask_encoding"], "grayscale")
        self.assertEqual(inspect_mask(png(Image.new("L", (1024, 1024))))["mask_pixels"], 0)
        with self.assertRaisesRegex(ValueError, "format, dimensions or mode"):
            inspect_mask(png(Image.new("RGB", (1024, 1024))))

    def test_camera_group_is_explicit_and_retains_published_type_conflict(self):
        views, masks = annotations(sample(), "fire_hood")
        self.assertEqual({row["object_id"] for row in views.values()}, {"fire_hood/NG/HS/S0132"})
        self.assertEqual({row["filename_code"] for row in views.values()}, {"QS"})
        self.assertEqual(Counter(row["official_view_code"] for row in views.values()), {"OK": 4, "QS": 1})
        self.assertEqual(len(masks), 1)
        broken = json.loads(sample())
        broken["test"].pop()
        with self.assertRaisesRegex(ValueError, "five-camera"):
            annotations(json.dumps(broken).encode(), "fire_hood")

    def test_invisible_requires_evidence_in_the_same_object(self):
        first = dict(object_id="a", capture_timestamp="t", visibility="invisible")
        second = dict(object_id="a", capture_timestamp="t", visibility="excluded")
        self.assertEqual(review_samples([first, second]), 1)
        self.assertEqual(first["visibility"], "excluded")
        first["visibility"] = "invisible"
        second["visibility"] = "visible"
        self.assertEqual(review_samples([first, second]), 0)
        self.assertEqual(first["visibility"], "invisible")

    def test_cross_category_duplicate_quarantines_entire_objects(self):
        rows = []
        for category in ("cat00", "cat01"):
            for camera in ("one", "two"):
                key = f"{category}/{camera}"
                fingerprint = digest(camera if camera == "one" else key)
                rows.append(dict(view_id=key, object_id=category + "/sample", category=category,
                                 source_sha256=fingerprint, rgb_sha256=fingerprint, mask_sha256=None,
                                 visibility="normal", visibility_evidence="fixture"))
        groups, evidence = group_duplicates(rows)
        self.assertEqual(len(groups), 1)
        self.assertEqual(evidence["source_duplicate_sets"], 1)
        self.assertEqual(evidence["rgb_duplicate_sets"], 1)
        assign_roles(groups, {f"cat{i:02d}" for i in range(30)}, seed=42)
        self.assertEqual(Counter(row["role"] for row in rows), {"quarantine": 4})


if __name__ == "__main__":
    unittest.main()
