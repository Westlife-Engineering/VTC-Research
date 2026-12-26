"""Tests for source masks and P0 role isolation."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

import numpy as np
from PIL import Image

from fad.audit import assignments, duplicate_groups, eligible_groups, rank_key
from fad.audit_sources import real_annotations
from fad.data import load_mask, load_rgb, read_manifest, rgb_sha256, validate_manifest


def _png(image):
    buffer = BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return buffer.getvalue()


def _row(path, mask_path=None):
    image = Path(path).read_bytes()
    mask = Path(mask_path).read_bytes() if mask_path else None
    with Image.open(BytesIO(image)) as decoded:
        width, height = decoded.size
        color_sha = rgb_sha256(decoded.convert("RGB"))
    area = 0 if mask is None else 1
    relative = "fabric/test_public/bad/001_regular.png" if mask else "fabric/test_public/good/001_regular.png"
    return {
        "id": f"a2/{relative}", "group": f"a2/{relative.rsplit('.', 1)[0]}",
        "dataset": "a2", "category": "fabric", "role": "dev", "official_pool": "test",
        "rank": 1, "rank_sha256": "0" * 64, "canonical_path": relative,
        "file_sha256": sha256(image).hexdigest(), "rgb_sha256": color_sha, "camera": None,
        "image_path": str(path), "image_member": None,
        "mask_path": str(mask_path) if mask_path else None, "mask_member": None,
        "mask_sha256": sha256(mask).hexdigest() if mask else None, "mask_pixels": area,
        "label": int(bool(mask)), "width": width, "height": height,
        "tiny": 0 < 400 * area < width * height, "group_stratum": "tiny" if mask else "normal",
        "lighting": "standard",
    }


class ManifestTests(unittest.TestCase):
    def test_original_coordinates_and_source_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            image_path, mask_path = directory / "image.png", directory / "mask.png"
            raw = np.zeros((23, 24), dtype=np.uint8)
            raw[4, 8] = 255
            image_path.write_bytes(_png(raw))
            mask_path.write_bytes(_png(raw))
            row = _row(image_path, mask_path)
            validate_manifest([row])
            rgb = load_rgb(row)
            self.assertEqual((rgb.mode, rgb.size), ("RGB", (24, 23)))
            self.assertEqual(rgb.getpixel((8, 4)), (255, 255, 255))
            mask = load_mask(row)
            self.assertEqual(mask.dtype, bool)
            self.assertEqual(int(mask.sum()), 1)
            self.assertTrue(mask[4, 8])
            self.assertEqual(load_mask(_row(image_path)).sum(), 0)
            image_path.write_bytes(_png(raw[:, ::-1]))
            with self.assertRaisesRegex(ValueError, "bytes changed"):
                load_rgb(row)

    def test_real_zip_grayscale_foreground_is_nonzero(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "category.zip"
            array = np.array([[0, 1, 255], [0, 0, 0]], dtype=np.uint8)
            payload = _png(array)
            member = "mint/NG/QS/S0001/mask.png"
            with ZipFile(path, "w") as archive:
                archive.writestr(member, payload)
            row = {
                "id": "real/fixture", "dataset": "real", "label": 1, "width": 3, "height": 2,
                "mask_pixels": 2, "mask_path": str(path), "mask_member": member,
                "mask_sha256": sha256(payload).hexdigest(),
            }
            np.testing.assert_array_equal(load_mask(row), array > 0)

    def test_tiny_boundary_and_frozen_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            image_path, mask_path = directory / "image.png", directory / "mask.png"
            raw = np.zeros((20, 20), dtype=np.uint8)
            raw[1, 0] = 255
            image_path.write_bytes(_png(raw))
            mask_path.write_bytes(_png(raw))
            row = _row(image_path, mask_path)
            self.assertFalse(row["tiny"])
            manifest = directory / "manifest.jsonl"
            content = (json.dumps(row) + "\n").encode()
            manifest.write_bytes(content)
            self.assertEqual(read_manifest(manifest, sha256(content).hexdigest()), [row])
            with self.assertRaisesRegex(ValueError, "differs from frozen"):
                read_manifest(manifest, "0" * 64)
            with self.assertRaisesRegex(ValueError, "tiny flag"):
                validate_manifest([dict(row, tiny=True)])
            with self.assertRaisesRegex(ValueError, "group crosses roles"):
                validate_manifest([row, dict(row, id="other", role="confirm", category="walnuts")])


class SplitTests(unittest.TestCase):
    def test_alternating_test_cap_and_calibration_fallback(self):
        ranked = [(i, f"hash-{i}", []) for i in range(1, 132)]
        selected = assignments(("real", "mint", "test", 1), ranked)
        self.assertEqual(sum(role == "dev" for role, _ in selected), 64)
        self.assertEqual(sum(role == "confirm" for role, _ in selected), 64)
        self.assertEqual([entry[0] for role, entry in selected if role == "dev"][:3], [1, 3, 5])

        fallback = assignments(("real", "mint", "train", 0), ranked[:20])
        self.assertEqual([entry[0] for role, entry in fallback if role == "cal"][-2:], [3, 2])
        self.assertEqual([role for role, _ in fallback if role != "cal"], ["ref"])
        capped = assignments(("real", "mint", "train", 0), ranked)
        self.assertEqual([role for role, _ in capped[:3]], ["ref", "ref2", "ref3"])
        self.assertEqual(len(capped), 35)

    def test_rank_is_role_independent(self):
        row = dict(dataset="real", category="mint", official_pool="test", group="real/mint/OK/S0001",
                   label=0, canonical_path="mint/OK/S0001/mint_0001_OK_C1_20230908131600.jpg")
        digest = sha256(b"E001/42/real/mint/test/normal/real/mint/OK/S0001").hexdigest()
        self.assertEqual(rank_key(row), (digest, row["canonical_path"]))
        self.assertEqual(rank_key(dict(row, role="confirm")), rank_key(dict(row, role="dev")))

    def test_hash_quarantines_every_view_of_both_groups(self):
        a = dict(dataset="real", category="mint", label=0, mask_sha256=None, rgb_sha256="same",
                 file_sha256="a", id="a", group="one", official_pool="train", camera="C1",
                 canonical_path="mint/OK/a")
        b = dict(a, id="b", group="two", official_pool="test", file_sha256="b")
        sibling = dict(b, id="c", rgb_sha256="other", file_sha256="c", camera="C2")
        isolated, collisions = duplicate_groups([a, b, sibling])
        self.assertEqual(isolated, {"one", "two"})
        self.assertEqual(collisions[0]["field"], "rgb_sha256")
        eligible, excluded = eligible_groups([a, b, sibling], isolated)
        self.assertFalse(eligible)
        self.assertEqual({r["id"] for r in excluded}, {"a", "b", "c"})

    def test_ordinary_json_checks_all_five_cameras(self):
        rows = []
        for camera in range(1, 6):
            image = f"NG/QS/S0001/mint_0001_NG_QS_C{camera}_20230908175027.jpg"
            mask = None if camera == 1 else image.replace(".jpg", ".png")
            rows.append(dict(category="mint", image_path=image, mask_path=mask, anomaly_class="QS" if mask else "OK"))
        meta = dict(prefix="mint/", normal_class="OK", pre_transform=False)
        document = dict(meta=meta, train=[], test=rows)
        actual, _, groups = real_annotations(json.dumps(document), "mint", Path("mint.zip"))
        self.assertEqual(groups, 1)
        self.assertEqual(sorted(r["camera"] for r in actual.values()), ["C1", "C2", "C3", "C4", "C5"])
        for row in actual.values():
            row["mask_pixels"] = 4 if row["label"] else 0
        candidates, excluded = eligible_groups(list(actual.values()), set())
        self.assertFalse(candidates)
        self.assertEqual([r["reason"] for r in excluded], ["c1_invisible_other_view_visible"])
        document["test"] = rows[:-1]
        with self.assertRaisesRegex(ValueError, "five-camera"):
            real_annotations(json.dumps(document), "mint", Path("mint.zip"))


if __name__ == "__main__":
    unittest.main()
