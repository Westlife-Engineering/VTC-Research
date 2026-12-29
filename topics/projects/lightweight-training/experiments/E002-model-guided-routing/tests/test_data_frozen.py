"""The frozen sample under $E002_RUN/data against the catalog, the files on disk and pilot.json."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import unittest

import numpy as np
from PIL import Image

from e002 import catalog, config, materialize, questions, split
from e002.config import digest, load_pilot

DATA = Path(os.environ["E002_RUN"]).resolve() / "data" if os.environ.get("E002_RUN") else None
FILES = ("manifest.json", "pairs.jsonl", "items.jsonl", "supports.jsonl", "questions.jsonl", "gaps.jsonl", "qc.json")


def load(name):
    return [json.loads(line) for line in (DATA / name).read_text(encoding="utf-8").splitlines()]


def tally(rows, key):
    return dict(sorted(Counter(key(row) for row in rows).items()))


@unittest.skipUnless(DATA and (DATA / "MANIFEST.sha256").is_file(), "no frozen sample under $E002_RUN/data")
class FrozenSampleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pilot = load_pilot()
        cls.book = catalog.load(pilot=cls.pilot)
        cls.catalog = {row["view_id"]: row for row in cls.book["rows"]}
        cls.edge = cls.pilot["model"]["edge"]
        cls.manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
        cls.pairs, cls.items, cls.supports = load("pairs.jsonl"), load("items.jsonl"), load("supports.jsonl")
        cls.asked, cls.gaps = load("questions.jsonl"), load("gaps.jsonl")
        cls.qc = json.loads((DATA / "qc.json").read_text(encoding="utf-8"))

    def test_manifest_hashes_match_the_files_and_the_inputs(self):
        lines = (DATA / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines()
        self.assertEqual(sorted(line.split("  ")[1] for line in lines), sorted(FILES))
        for line in lines:
            wanted, name = line.split("  ")
            self.assertEqual(digest(DATA / name), wanted, name)
        self.assertEqual(self.manifest["inputs"]["lock_sha256"], self.pilot["data"]["lock_sha256"])
        self.assertEqual(self.manifest["inputs"]["catalog_sha256"], self.pilot["data"]["catalog_sha256"])
        self.assertEqual(self.manifest["inputs"]["pilot_sha256"], digest(config.PILOT))
        self.assertEqual(self.manifest["products"], dict(discovery=self.pilot["data"]["discovery_products"],
                                                        reserved=self.pilot["data"]["reserved_products"]))

    def test_every_file_field_is_the_record_s_own_view(self):
        """Path, member hash, decoded RGB and resized digest are recomputed from disk for every record."""
        for record in self.items + self.supports:
            row = self.catalog[record["view_id"]]
            self.assertEqual(row["image_member"], row["view_id"])
            self.assertEqual(record["image"], "originals/" + record["view_id"], record["view_id"])
            self.assertEqual((record["image_sha256"], record["rgb_sha256"]), (row["source_sha256"], row["rgb_sha256"]))
            payload = (DATA / record["image"]).read_bytes()
            self.assertEqual(sha256(payload).hexdigest(), row["source_sha256"])
            with Image.open(BytesIO(payload)) as raster:
                rgb = raster.convert("RGB")
            self.assertEqual(materialize.rgb_digest(rgb), row["rgb_sha256"])
            resized = rgb.resize((self.edge, self.edge), Image.Resampling.BICUBIC)
            self.assertEqual(materialize.rgb_digest(resized), record["resized_sha256"])
            if row["mask_member"]:
                self.assertEqual((record["mask"], record["mask_sha256"]),
                                 ("originals/" + row["mask_member"], row["mask_sha256"]))
                self.assertEqual(sha256((DATA / record["mask"]).read_bytes()).hexdigest(), row["mask_sha256"])
            else:
                self.assertEqual((record["mask"], record["mask_sha256"], row["mask_sha256"]), (None, None, None))
            for key in ("object_id", "group_id", "camera", "s0_exposed"):
                self.assertEqual(record[key], row[key], f"{record['view_id']} {key}")
            if "mask_pixels" in record:
                self.assertEqual(record["mask_pixels"], row["mask_pixels"])
            self.assertEqual(record["product"], row["category"])
            self.assertEqual(record.get("role", row["visibility"]), row["visibility"])

    def test_counts_and_distinct_files(self):
        self.assertEqual(len(self.pairs), 2 * len(self.pilot["data"]["discovery_products"]))
        self.assertEqual((len(self.items), len(self.supports)), (2 * len(self.pairs), 2 * len(self.pairs)))
        images = [record["image"] for record in self.items + self.supports]
        self.assertEqual(len(set(images)), len(images))

    def test_supports_are_exactly_the_pairs_supports(self):
        by = {record["view_id"]: record for record in self.supports}
        self.assertEqual(len(by), len(self.supports))
        used = {}
        for pair in self.pairs:
            for label, view_id in pair["support"].items():
                if view_id is None:
                    continue
                record = by[view_id]
                self.assertEqual((record["label"], record["camera"], record["product"]),
                                 (label, pair["camera"], pair["product"]))
                self.assertEqual(self.catalog[view_id]["visibility"], "normal")
                support = self.manifest["per_product"][pair["product"]]["support"][label]
                self.assertEqual((record["group_id"], record["object_id"]), (support["group_id"], support["object_id"]))
                used.setdefault(view_id, []).append(pair["pair_id"])
        for view_id, record in by.items():
            self.assertEqual(sorted(record["pairs"]), sorted(used.get(view_id, [])))

    def test_items_match_their_pairs(self):
        by = {record["view_id"]: record for record in self.items}
        self.assertEqual(len(by), len(self.items))
        small = self.manifest["small_batch_pairs"]
        self.assertEqual(len(small), self.pilot["data"]["nested_pair_cap"])
        for pair in self.pairs:
            for side, role in ((pair["normal"], "normal"), (pair["visible"], "visible")):
                record = by[side["view_id"]]
                self.assertEqual(record["pair_id"], pair["pair_id"])
                self.assertEqual((record["role"], record["camera"], record["product"]),
                                 (role, pair["camera"], pair["product"]))
                self.assertEqual((record["object_id"], record["group_id"]), (side["object_id"], side["group_id"]))
                self.assertEqual(record["small_batch"], pair["pair_id"] in small)
                self.assertEqual(record["area_bin"], side["area_bin"])
            self.assertEqual(pair["small_batch"], pair["pair_id"] in small)
            self.assertEqual(pair["pair_id"], split.hhex(self.pilot["seed"], "e002-pair",
                                                         [pair["visible"]["view_id"], pair["normal"]["view_id"]]))

    def test_every_question_rebuilds_from_its_item(self):
        items = {record["view_id"]: record for record in self.items}
        seen = set()
        for ask in self.asked:
            item = items[ask["view_id"]]
            self.assertEqual(ask["question_id"], f"{ask['view_id']}::{ask['kind']}")
            self.assertNotIn(ask["question_id"], seen)
            seen.add(ask["question_id"])
            menu = questions.menu_for(item["pair_id"], ask["kind"], self.pilot["seed"])
            rebuilt = questions.make_question(item, item["pair_id"], ask["kind"],
                                               {ask["kind"]: ask["truth_semantic"]}, menu, self.pilot)
            self.assertEqual(rebuilt, ask)
            self.assertEqual(ask["truth_letter"], ask["truth_semantic"] if ask["kind"] == "binary"
                             else questions.letter(menu, ask["truth_semantic"]))
            if ask["kind"] == "binary":
                self.assertEqual(ask["truth_semantic"], "Yes" if item["role"] == "visible" else "No")
            elif item["role"] == "normal":
                self.assertEqual(ask["truth_semantic"], questions.NONE)
            elif ask["kind"] == "type":
                self.assertEqual(ask["truth_semantic"], item["defect_code"])
            else:
                with Image.open(DATA / item["mask"]) as raster:
                    self.assertEqual(ask["truth_semantic"], questions.quadrant(np.asarray(raster) > 0)[0])
        for item in self.items:
            self.assertIn(f"{item['view_id']}::binary", seen)
        for gap in self.gaps:
            self.assertNotIn(f"{gap['view_id']}::{gap['kind']}", seen)
            self.assertIn(gap["kind"], ("type", "location"))

    def test_gaps_complete_the_three_questions_per_item(self):
        self.assertEqual(len(self.asked) + len(self.gaps), 3 * len(self.items))
        self.assertEqual(self.manifest["counts"]["gaps"], tally(self.gaps, lambda row: row["reason"]))

    def test_manifest_counts_and_roles(self):
        counts = self.manifest["counts"]
        self.assertEqual((counts["pairs"], counts["items"]), (len(self.pairs), len(self.items)))
        self.assertEqual(counts["questions"]["binary"], tally(self.items, lambda row: row["role"]))
        self.assertEqual(sum(sum(kind.values()) for kind in counts["questions"].values()), len(self.asked))
        per = self.manifest["per_product"]
        roles = {"support": {entry["group_id"] for info in per.values() for entry in info["support"].values()},
                 "reserve": {group for info in per.values() for groups in info["reserved"].values() for group in groups},
                 "query": {record["group_id"] for record in self.items}}
        split.check_isolation(self.book["rows"], roles)
        self.assertEqual(len(roles["query"]), len(self.items))

    def test_coverage_counts_truth_and_correct_letter_apart(self):
        coverage = self.manifest["coverage"]

        def counts(field, kind, role=None):
            return tally([row for row in self.asked if row["kind"] == kind
                          and (role is None or row["role"] == role)], lambda row: row[field])

        for field, name in (("truth_semantic", "by_truth"), ("truth_letter", "by_correct_letter")):
            self.assertEqual(coverage[name], {kind: counts(field, kind) for kind in questions.KINDS})
            self.assertEqual(coverage["by_role_" + name[3:]],
                             {kind: {role: counts(field, kind, role) for role in ("normal", "visible")}
                              for kind in questions.KINDS})
        self.assertEqual(set(coverage["by_truth"]["location"]), set(questions.QUADRANTS) | {questions.NONE})
        self.assertEqual(set(coverage["by_correct_letter"]["location"]), set(questions.menu_for("x", "location", 42)))
        self.assertEqual(coverage["by_truth"]["binary"], coverage["by_correct_letter"]["binary"])

    def test_qc_screened_every_query_and_quarantined_nothing(self):
        self.assertEqual((self.qc["quarantine"], self.manifest["excluded_views"]), ({}, {}))
        screened = {item["a"] for item in self.qc["comparisons"] if item["relation"] == "query-vs-R1-support"}
        self.assertEqual(screened, {record["view_id"] for record in self.items})


if __name__ == "__main__":
    unittest.main()
