from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from safetensors.torch import save_file

from bank.assets import AP192, FIELDS, MERGER, MODEL_REVISION, P61, tensor_hash
from bank.router import BankRouter
from ivt.route import Arm
from realbank import RealBankSelector
from realbank.asset import ARCHIVE, RECIPE, SCHEMA, load_product
from realbank.build import cross_bank_maps
from realbank.sources import (
    BINARY_CAL_SHA, BUDGETS, CAMERAS, CATALOG_SHA, DATASET, EDGE, GRID, LOCK_SHA, REVISION,
    balanced_members, digest, independent, member_sources,
)


def views(role, number):
    groups = {}
    for i in range(number):
        group = f"widget/OK/{role}{i}"
        groups[group] = {}
        for camera in CAMERAS:
            view = f"{group}/{camera}.jpg"
            groups[group][camera] = {
                "role": role, "category": "widget", "camera": camera, "view_id": view,
                "object_id": group, "group_id": group, "source_sha256": digest([view, "raw"]),
                "rgb_sha256": digest([view, "rgb"]),
            }
    return groups


class SourceTests(unittest.TestCase):
    def test_one_image_per_physical_group_and_deterministic_cameras(self):
        groups = views("bank", 32)
        chosen = balanced_members(groups, "bank")
        self.assertEqual(chosen, balanced_members(dict(reversed(list(groups.items()))), "bank"))
        self.assertEqual(Counter(r["camera"] for r in chosen), dict(zip(CAMERAS, [7, 7, 6, 6, 6])))
        self.assertEqual({r["group_id"] for r in chosen}, set(groups))
        independent(chosen, balanced_members(views("calibration", 24), "cal"))
        self.assertEqual(len(balanced_members(views("calibration", 45), "cal")), 32)

    def test_another_camera_of_same_object_is_not_independent(self):
        chosen = balanced_members(views("bank", 32), "bank")
        alias = dict(chosen[0], role="calibration", camera="C5", view_id="new-id",
                     source_sha256="different-bytes", rgb_sha256="different-pixels")
        with self.assertRaisesRegex(ValueError, "object_id"):
            independent(chosen, (alias,))

    def test_independent_merger_nearest_map(self):
        normal = torch.tensor([[1., 0.], [0., 1.]])
        probes = [torch.tensor([[2., 0.], [-1., 0.]])]
        with patch("realbank.build.CELLS", 2):
            scores = cross_bank_maps(normal, probes, torch.device("cpu"))
        self.assertEqual(scores.tolist(), [[[0., 1.]]])


class AssetTests(unittest.TestCase):
    def bank(self, destination):
        refs = list(balanced_members(views("bank", 32), "bank"))
        cal = list(balanced_members(views("calibration", 24), "cal"))
        fields = {}
        for field in FIELDS[P61]:
            if field == "window3":
                fields[field] = torch.ones(2, 2, dtype=torch.float32)
                continue
            cells = 2 if field == "merger" else 8
            fields[field] = torch.arange(32, dtype=torch.bfloat16).repeat_interleave(cells)[:, None].expand(-1, 3).clone()
            for row, image in zip(refs, fields[field].split(cells)):
                row.setdefault("features", {})[field] = tensor_hash(image)
        identity_sha = digest([member_sources(refs), member_sources(cal)])
        record = {
            "schema": SCHEMA, "recipe": RECIPE, "dataset": DATASET, "dataset_revision": REVISION,
            "revision": MODEL_REVISION, "partition": "train-bank", "category": "widget",
            "edge": EDGE, "shape": GRID, "budgets": BUDGETS, "source_lock_sha256": LOCK_SHA,
            "source_catalog_sha256": CATALOG_SHA, "binary_calibration_sha256": BINARY_CAL_SHA,
            "methods": [AP192, P61, MERGER], "file": ARCHIVE, "sha256": "a" * 64,
            "references": refs, "calibration": cal, "source_manifest_sha256": identity_sha,
            "reference_order_sha256": digest(refs), "calibration_order_sha256": digest(cal),
            "fields": {k: {"sha": tensor_hash(v)} for k, v in fields.items()},
            "stats": {
                method: {"layers": [[[[0.]] * count], [[[1.]] * count]],
                         "PKB0131": [[0.], [1.]], "MS0297": [[0.], [1.]]}
                for method, count in ((MERGER, 1), (P61, 4))
            },
            "maps": {method: {"sha256": "b" * 64} for method in (MERGER, P61)},
        }
        save_file(fields, destination / ARCHIVE, metadata={"source_manifest_sha256": identity_sha})
        (destination / "bank.json").write_text(json.dumps(record))
        return record

    def test_ap_selects_the_exact_camera_slice_while_p61_reads_full_bank(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            category = root / "widget"
            category.mkdir()
            record = self.bank(category)
            with (patch("realbank.asset.CELLS", 2), patch("realbank.asset.FEATURE_DIM", 3),
                  patch("realbank.asset.PATCH_DIM", 3), patch("realbank.asset.BankRouter", side_effect=lambda _, bank: bank)):
                ap, scope = load_product(AP192, root, "widget", "C4", pin_memory=False)
                self.assertEqual(ap.references, 6)
                self.assertEqual(set(ap.raw), {"layer16"})
                self.assertEqual(ap.raw["layer16"][0].tolist(), [20., 20., 20.])
                self.assertEqual(scope["bank_template_id"], record["references"][20]["view_id"])
                p61, scope = load_product(P61, root, "widget", "C4", pin_memory=False)
                self.assertEqual(p61.references, 32)
                self.assertEqual(set(p61.raw), set(FIELDS[P61]))
                self.assertIsNone(scope["bank_template_id"])
                merger, scope = load_product(MERGER, root, "widget", "C4", pin_memory=False)
                self.assertEqual(set(merger.raw), {"merger", "window3"})
                self.assertEqual(scope["bank_calibration_views"], 24)

                record["references"][20]["features"]["layer16"] = "c" * 64
                record["reference_order_sha256"] = digest(record["references"])
                (category / "bank.json").write_text(json.dumps(record))
                with self.assertRaisesRegex(ValueError, "fingerprint"):
                    load_product(AP192, root, "widget", "C4", pin_memory=False)

    def test_correct_budget_passed_to_exact_ap_strategy(self):
        visual = torch.zeros(576, 3584, dtype=torch.bfloat16)
        patches = torch.zeros(2304, 1280, dtype=torch.bfloat16)
        bank = SimpleNamespace(shape=GRID, references=6, raw={"layer16": torch.zeros(6 * 2304, 1280,
                               dtype=torch.bfloat16)}, source_hash="dummy", normal_maps_hash=None)
        router = BankRouter(AP192, bank)
        prompt = SimpleNamespace(query=visual, blocks={16: patches}, shape=GRID, inverse=None, ref_n=0)
        wrapped = RealBankSelector(None, (), ())
        wrapped.banks[AP192, "widget", "C4"] = router, {"bank_template_id": "normal-template"}
        scores = torch.arange(576, dtype=torch.float32)
        with (patch("bank.router.normalize", side_effect=lambda x: x),
              patch("bank.router.patch_scores", return_value=(scores, torch.ones_like(scores)))):
            for divisor, k in zip((3, 8), BUDGETS):
                result, info = wrapped.pick(Arm(AP192, divisor), prompt, (DATASET, "widget"), camera="C4")
                self.assertTrue(torch.equal(result, torch.arange(576 - k, 576)))
                self.assertEqual(info["bank_template_id"], "normal-template")
            with self.assertRaisesRegex(ValueError, "camera"):
                wrapped.pick(Arm(AP192, 3), prompt, (DATASET, "widget"))
        wrapped.delegate = Mock()
        wrapped.pick(Arm("uniform", 3), prompt, (DATASET, "widget"), camera="C4")
        wrapped.delegate.pick.assert_called_once_with(
            Arm("uniform", 3), prompt, trace=False, meter=None,
        )


if __name__ == "__main__":
    unittest.main()
