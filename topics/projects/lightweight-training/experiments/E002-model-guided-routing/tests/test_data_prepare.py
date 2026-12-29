"""Support records, file-field ownership, screening and item description in the E002 freeze."""
from __future__ import annotations

import unittest

import numpy as np
from PIL import Image

from e002 import prepare, questions


def image(colour, shift=(0, 0)):
    canvas = np.full((256, 256, 3), (20, 40, 60), dtype=np.uint8)
    y, x = shift
    canvas[40 + y:200 + y, 60 + x:180 + x] = colour
    return Image.fromarray(canvas)


def side(view_id, group, visibility="normal"):
    visible = visibility == "visible"
    return dict(view_id=view_id, object_id=group, group_id=group, camera="C1", visibility=visibility,
                mask_pixels=None if not visible else 900, area_bin="tiny" if visible else "normal", s0_exposed=False)


def plan(*pairs):
    return dict(products=dict(discovery=["toy"]), per_product={"toy": dict(pairs=list(pairs))}, small_batch=[])


def catalog_row(name, mask=False):
    return dict(view_id=name, object_id=name, group_id=name, visibility="visible" if mask else "normal",
                object_defect_code="HS" if mask else "OK", s0_exposed=False, image_member=name,
                source_sha256=name + "-src", rgb_sha256=name + "-rgb",
                mask_member=name + ".png" if mask else None, mask_sha256=name + "-mask" if mask else None)


def checked_view(name, mask=False):
    return dict(image="originals/" + name, image_sha256=name + "-src", rgb_sha256=name + "-rgb",
                resized_sha256=name + "-672", mask="originals/" + name + ".png" if mask else None,
                mask_sha256=name + "-mask" if mask else None)


ALIGN = dict(ncc=0.5, shift_cells=[0.5, -1.0], ncc_aligned=0.9)


class SupportRecordTests(unittest.TestCase):
    def test_each_support_carries_its_own_view_s_files(self):
        names = ("a.jpg", "b.jpg", "z.jpg")
        lookup = {name: catalog_row(name) for name in names}
        checked = {name: checked_view(name) for name in names}
        uses = [dict(view_id=name, label="R1", product="toy", camera="C1", pairs=["p"]) for name in names]
        records = [prepare.describe_support(use, lookup, checked) for use in uses]
        self.assertEqual([record["view_id"] for record in records], list(names))
        self.assertEqual([record["image"] for record in records], ["originals/" + name for name in names])
        for field, suffix in (("image_sha256", "-src"), ("rgb_sha256", "-rgb"), ("resized_sha256", "-672")):
            self.assertEqual([record[field] for record in records], [name + suffix for name in names])
        self.assertEqual([record["mask"] for record in records], [None] * 3)
        prepare.check_files(records, lookup)

    def test_check_files_rejects_borrowed_or_wrong_fields(self):
        lookup = {"q.jpg": catalog_row("q.jpg", mask=True), "s.jpg": catalog_row("s.jpg")}
        query = dict(view_id="q.jpg", **checked_view("q.jpg", mask=True))
        support = dict(view_id="s.jpg", **checked_view("s.jpg"))
        prepare.check_files([query, support], lookup)
        for field, value in (("image", "originals/s.jpg"), ("image_sha256", "s.jpg-src"), ("rgb_sha256", "s.jpg-rgb"),
                             ("mask", None), ("mask_sha256", "q.jpg-src"), ("image", "q.jpg"), ("mask", "q.jpg")):
            with self.assertRaises(ValueError, msg=f"{field}={value}"):
                prepare.check_files([dict(query, **{field: value})], lookup)
        with self.assertRaises(ValueError):
            prepare.check_files([dict(support, mask="originals/q.jpg.png")], lookup)


class ScreenTests(unittest.TestCase):
    def test_near_duplicates_isolate_the_query_and_the_later_of_two_queries(self):
        pairs = [dict(pair_id="p1", product="toy", camera="C1", normal=side("n1", "g-n1"),
                      visible=side("v1", "g-v1", "visible"), support={"R1": "s1", "R2": None}),
                 dict(pair_id="p2", product="toy", camera="C1", normal=side("n2", "g-n2"),
                      visible=side("v2", "g-v2", "visible"), support={"R1": "s1", "R2": None})]
        moved = image((200, 30, 30), (37, 11))
        checked = {"s1": {"rgb": image((200, 30, 30))}, "n1": {"rgb": moved}, "v1": {"rgb": image((200, 30, 30))},
                   "n2": {"rgb": moved.copy()}, "v2": {"rgb": image((30, 200, 30))}}
        cameras = {name: {"camera": "C1"} for name in checked}
        report = prepare.screen(plan(*pairs), cameras, checked)
        self.assertEqual(sorted(report["quarantine"]), ["n2", "v1"])
        self.assertTrue(report["quarantine"]["v1"][0].startswith("query-vs-R1-support with s1"))
        self.assertTrue(report["quarantine"]["n2"][0].startswith("query-vs-query with n1"))
        relations = [item["relation"] for item in report["comparisons"]]
        self.assertEqual(relations.count("query-vs-R1-support"), 4)
        self.assertEqual(relations.count("pair-visible-vs-normal"), 2)
        self.assertEqual(relations.count("query-vs-query"), 4)
        self.assertEqual(sum("near-duplicate" in item["flags"] for item in report["comparisons"]), 2)

    def test_cross_camera_queries_are_only_checked_for_duplicates(self):
        pairs = [dict(pair_id="p1", product="toy", camera="C1", normal=side("n1", "g-n1"),
                      visible=side("v1", "g-v1", "visible"), support={"R1": "s1", "R2": None}),
                 dict(pair_id="p2", product="toy", camera="C2", normal=side("n2", "g-n2"),
                      visible=side("v2", "g-v2", "visible"), support={"R1": "s2", "R2": None})]
        checked = {name: {"rgb": image((200, 30, 30), (index * 29, index * 17))}
                   for index, name in enumerate(("s1", "s2", "n1", "v1", "n2", "v2"))}
        cameras = {name: {"camera": "C1"} for name in ("s1", "n1", "v1")} | {name: {"camera": "C2"} for name in ("s2", "n2", "v2")}
        report = prepare.screen(plan(*pairs), cameras, checked)
        self.assertEqual(report["quarantine"], {})
        across = [item for item in report["comparisons"] if item["relation"] == "query-vs-query" and not item["same_camera"]]
        self.assertEqual(len(across), 4)
        self.assertTrue(all(item["ncc"] is None for item in across))


class DescribeTests(unittest.TestCase):
    def test_visible_item_carries_label_geometry_and_its_truth(self):
        foreground = np.zeros((1024, 1024), dtype=bool)
        foreground[256:384, 128:256] = True
        row = dict(catalog_row("v.jpg", mask=True), object_id="g", group_id="g", official_view_code="HS",
                   defect_type="scratch", mask_pixels=16384, visibility_evidence="synthetic")
        view = dict(checked_view("v.jpg", mask=True), foreground=foreground)
        item, truth, unavailable = prepare.describe(
            dict(pair_id="p", product="toy", camera="C1"), dict(side("v.jpg", "g", "visible"), mask_pixels=16384),
            {"v.jpg": row}, {"v.jpg": view},
            set(), [], {"v.jpg": ALIGN})
        self.assertEqual((truth, unavailable), ({"binary": "Yes", "type": "HS", "location": "upper-left"}, {}))
        self.assertEqual((item["role"], item["quadrant"], item["area_bin"]), ("visible", "upper-left", "tiny"))
        self.assertEqual((item["fg_fraction"], item["mask_pixels"]), (16384 / 1048576, 16384))
        self.assertEqual(item["quadrant_counts"], dict(zip(questions.QUADRANTS, (16384, 0, 0, 0))))
        self.assertEqual((len(item["coverage"]), len(item["coverage"][0])), (24, 24))
        self.assertEqual(round(sum(map(sum, item["coverage"])), 6), 9.0)
        self.assertEqual([[item["coverage"][r][c] for c in (2, 3, 5, 6)] for r in (5, 6, 8, 9)],
                         [[0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 1.0, 0.0], [0.0, 1.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
        self.assertEqual(item["alignment"], ALIGN)
        self.assertEqual(item["image"], "originals/v.jpg")
        prepare.check_files([item], {"v.jpg": row})
        row = dict(catalog_row("n.jpg"), object_id="g", group_id="g", official_view_code="OK", defect_type=None,
                   mask_pixels=None, visibility_evidence="synthetic")
        item, truth, unavailable = prepare.describe(
            dict(pair_id="p", product="toy", camera="C1"), side("n.jpg", "g"), {"n.jpg": row},
            {"n.jpg": dict(checked_view("n.jpg"), foreground=None)}, set(), [], {"n.jpg": ALIGN})
        self.assertEqual((truth, unavailable), ({"binary": "No", "type": questions.NONE, "location": questions.NONE}, {}))
        self.assertEqual((item["coverage"], item["mask"], item["mask_pixels"], item["area_bin"], item["quadrant"]),
                         (None, None, None, "normal", None))


if __name__ == "__main__":
    unittest.main()
