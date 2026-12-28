"""CPU checks on the original six panels and synthetic routing schedules."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from lt.train_extension import (BASE, allowed, existing, image_index, priors, schedule_audit, select,
                                stratified_order, training_rows, uniform_order, validate_rows, wire)


ROOT = Path(os.environ["LT_ROOT"]) / "manifests"


class Sampling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panels = existing(ROOT)

    def test_filter_before_json(self):
        cats = {"included"}
        self.assertFalse(allowed(b'{"role":"reserved",invalid', cats))
        self.assertFalse(allowed(b'{"role":"train","category":"unknown",invalid', cats))
        good = b'{"role":"train","category":"included"}'
        data = [b'{"role":"unavailable",invalid', b'{"role":"train","category":"unknown",invalid', good]
        with patch("lt.train_extension.CATALOG", sha256(b"".join(data)).hexdigest()):
            with patch.object(Path, "open") as stream:
                stream.return_value.__enter__.return_value = data
                self.assertEqual(list(training_rows(ROOT, cats)), [json.loads(good)])

    def test_input_and_support_locks(self):
        rows = self.panels["warm"]
        validate_rows(rows)
        self.assertEqual(sha256(wire(rows)).hexdigest(), BASE["warm"][1])
        idx = image_index(self.panels, [])
        self.assertEqual({v["panel"] for v in idx.values()}, set(self.panels) | {"reference", "bank"})
        clone = deepcopy(rows[0])
        clone["view_id"] = "new"
        clone["group_id"] = "new"
        with self.assertRaises(AssertionError):
            image_index(self.panels, [clone])
        clone["support_role"] = "bank"
        with self.assertRaises(AssertionError):
            image_index({}, [clone])

    def test_selection_excludes_sibling_after_pick(self):
        pool = {}
        for i, vis in enumerate(["visible"]*4+["normal"]*2+["invisible"]*2):
            pool[i] = {j: dict(group_id=i, view_id=f"{i}-{j}", visibility=vis, camera=str(j), category="p",
                               mask_pixels=100 if vis=="visible" else 0) for j in (1, 2)}
        with patch("lt.train_extension.labels", lambda *_: ("ok",)):
            selected, skipped = select(pool, 8)
            self.assertEqual(len({v["group_id"] for v, _ in selected}), 8)
            self.assertEqual(skipped, 0)
            with self.assertRaises(ValueError):
                select(pool, 16)

    def test_block_constraint(self):
        rows = self.panels["warm"]
        for a, b in ((0, 8), (1, 8), (2, 8), (3, 8)):
            if rows[a]["visibility"] != rows[b]["visibility"]:
                break
        other = rows.copy()
        other[a], other[b] = other[b], other[a]
        with self.assertRaises(AssertionError):
            validate_rows(other)

    def test_frozen_permutations(self):
        rows = self.panels["warm"]
        for perm in (uniform_order(len(rows)), stratified_order(rows)):
            self.assertEqual(len(perm), len(rows))
            for i in range(0, len(rows), 4):
                self.assertEqual(sorted(perm[i:i+4]), list(range(i, i+4)))
        self.assertEqual(uniform_order(3072)[:768], uniform_order(768))
        self.assertEqual(stratified_order(rows*2)[:768], stratified_order(rows))
        self.assertEqual(stratified_order(rows), stratified_order([dict(r, questions={}) for r in rows]))

    def test_statistics_and_multiplicity(self):
        rows = self.panels["warm"]
        a = schedule_audit(rows, draws=29)
        self.assertEqual(a, schedule_audit(rows, draws=29))
        for v in a["allocations"]["768"].values():
            self.assertTrue(0 < v["p"] <= v["holm"] <= 1)
            self.assertEqual(v["n"], sum(sum(x.values()) for x in v["counts"].values()))
        counts = a["allocations"]["768"]["code"]["counts"]
        self.assertEqual([counts[k]["YW"] for k in ("global", "div", "pool")], [0, 0, 4])
        balanced = [rows[j] for j in stratified_order(rows)]
        self.assertEqual(Counter(r["visibility"] for r in balanced[::3]), dict(visible=128, normal=64, invisible=64))

    def test_metadata_probe_has_no_test_fit(self):
        train, test = self.panels["warm"], self.panels["dev1"]
        keys = ("category", "camera")
        self.assertEqual(priors(train, test, keys), priors(train[::-1], test[::-1], keys))
        self.assertEqual(priors(train, test, keys), priors(train, test[:96], keys)+priors(train, test[96:], keys))


if __name__ == "__main__":
    unittest.main()
