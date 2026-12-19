"""Image roles and grids: the ported E005 partition equals the E005 original, and the
28-pixel alignment of a native image equals the processor's own smart_resize."""
from __future__ import annotations

import importlib.util
import json
import unittest

import numpy as np

from e007 import data
from e007.common import EXP, MODEL, PROMPT

E005 = EXP.parent / "E005-divprune-anomaly-routing" / "protocol.py"
spec = importlib.util.spec_from_file_location("e005_protocol", E005)
protocol = importlib.util.module_from_spec(spec)
spec.loader.exec_module(protocol)


def rows(seed=0):
    """Three products: multi-image dev groups, a dev group with a defect, more than 32 clean
    dev groups per product, calibration normals, test normals and defects, one quarantine."""
    rng = np.random.default_rng(seed)
    out, serial = [], 0

    def add(category, split, gold, group, pixel):
        nonlocal serial
        out.append(dict(id=f"{category}/{serial:04d}", source="VisA", prompt=PROMPT, category=category, split=split,
                        gold=int(gold), micro=bool(gold and rng.random() < 0.5), official="test" if split == "test" else "train",
                        group_id=group, pixel_sha=pixel, sha256=f"{serial:064x}", size=[1000, 700]))
        serial += 1

    for category in "abc":
        for g in range(45 if category != "b" else 33):
            add(category, "dev", 0, f"{category}-dev{g}", f"px-{category}-dev{g}")
        add(category, "dev", 0, f"{category}-wide0", f"px-{category}-wide0")
        add(category, "dev", 0, f"{category}-wide0", f"px-{category}-wide0")  # two images of one object
        add(category, "dev", 1, f"{category}-bad0", f"px-{category}-bad0")  # a defect: never a bank group
        add(category, "dev", 1, f"{category}-bad1", f"px-{category}-bad1")
        for i in range(30):
            add(category, "cal", 0, f"{category}-cal{i}", f"px-{category}-cal{i}")
        for i in range(20):
            add(category, "test", i % 2, f"{category}-test{i}", f"px-{category}-test{i}")
    add("a", "quarantined", 1, "a-quarantine", "px-a-quarantine")
    rng.shuffle(out)
    return out


class Partition(unittest.TestCase):
    def test_port_equals_the_e005_protocol(self):
        source = rows()
        mine_banks, mine_query = data.partition(source)
        want_banks, want_query = protocol.partition([dict(r) for r in source])
        self.assertEqual(sorted(mine_banks), ["a", "b", "c"])
        for category in mine_banks:
            self.assertEqual([s["id"] for s in mine_banks[category]], [s["id"] for s in want_banks[category]])
        self.assertEqual([s["id"] for s in mine_query], [s["id"] for s in want_query])

    def test_banks_hold_32_clean_dev_images_and_leave_the_rest_to_the_query(self):
        banks, query = data.partition(rows())
        self.assertEqual({c: len(v) for c, v in banks.items()}, {"a": 32, "b": 32, "c": 32})
        occupied = {s["group_id"] for pool in banks.values() for s in pool}
        self.assertFalse(any(s["group_id"] in occupied for s in query))
        self.assertTrue(all(not s["gold"] and s["split"] == "dev" for pool in banks.values() for s in pool))
        self.assertFalse(any(s["split"] == "quarantined" for s in query))
        self.assertFalse(any("bad" in s["group_id"] for pool in banks.values() for s in pool))
        self.assertEqual([s["category"] for s in query], sorted(s["category"] for s in query))
        source = rows()
        banks, query = data.partition(source)
        wide = [s for s in banks["a"] if s["group_id"] == "a-wide0"]  # a bank takes one image per group ...
        left = [s for s in query if s["group_id"] == "a-wide0"]  # ... and the rest of that group stays out
        self.assertIn((len(wide), len(left)), {(1, 0), (0, 2)})
        if wide:
            group = [s for s in source if s["group_id"] == "a-wide0"]
            self.assertEqual(wide[0]["id"], min(group, key=data.rank)["id"])

    def test_rank_is_the_salted_group_hash_then_the_image_id(self):
        sample = dict(group_id="VisA/candle/Data/Images/Anomaly/000.JPG", id="x")
        self.assertEqual(data.rank(sample), protocol.rank(sample))

    def test_leaks_are_rejected(self):
        base = rows()
        with self.assertRaises(AssertionError):  # a positive calibration image
            bad = dict(base[0], split="cal", gold=1)
            data.partition([bad])
        with self.assertRaises(AssertionError):  # a group shared by two products
            a = dict(base[0], category="a", split="test", group_id="shared", pixel_sha="same", official="test")
            b = dict(base[1], category="b", split="test", group_id="shared", pixel_sha="same", official="test")
            data.partition([a, b])
        with self.assertRaises(AssertionError):  # identical pixels under two group names
            a = dict(base[0], split="test", group_id="g1", pixel_sha="same", official="test")
            b = dict(base[1], split="test", group_id="g2", pixel_sha="same", official="test")
            data.partition([a, b])


class Grid(unittest.TestCase):
    def test_cells_equal_the_processor_alignment(self):
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize  # what 4.49.0 uses for Qwen2.5-VL
        config = MODEL / "preprocessor_config.json"
        if config.exists():  # the pinned processor settings when the model folder is present
            ip = json.loads(config.read_bytes())
            factor, low, high = ip["patch_size"] * ip["merge_size"], ip["min_pixels"], ip["max_pixels"]
        else:
            factor, low, high = 28, 4 * 28 * 28, 16384 * 28 * 28
        rng = np.random.default_rng(0)
        sizes = [(int(w), int(h)) for w, h in rng.integers(256, 1700, size=(400, 2))]
        sizes += [(1024, 1024), (700, 700), (1562, 1070), (1274, 960), (1500, 1000), (960, 1176)]
        for width, height in sizes:
            if not low <= width * height <= high:
                continue
            rows, columns = data.cells((width, height), factor)
            self.assertEqual((rows * factor, columns * factor), smart_resize(height, width, factor, low, high), (width, height))

    def test_budget_keeps_one_third_rounding_half_up(self):
        self.assertEqual([data.budget(n) for n in (575, 576, 577, 626, 627, 628, 1369)], [192, 192, 192, 209, 209, 209, 456])


if __name__ == "__main__":
    unittest.main()
