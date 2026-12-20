from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from diagnostics import editplan
from diagnostics.geometry import Case, Grid, defect_regions
from diagnostics.operators import Editor, SEEDS, budget


def _json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def _jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return sha256(path.read_bytes()).hexdigest()


class EditPlanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture = TemporaryDirectory()
        cls.addClassCleanup(fixture.cleanup)
        cls.root = Path(fixture.name)
        (cls.root / "native").mkdir()
        mask = np.zeros(editplan.GRID.source_hw, dtype=np.uint8)
        mask[3:10, 48:72] = 100
        mask[55:78, 51:82] = 220
        path = cls.root / "native/m.png"
        Image.fromarray(mask).save(path)
        common = dict(role="design", height=1024, width=1024, category="part", camera="C2",
                      dataset_revision="fixture-revision", rgb_sha256="9" * 64)
        cls.visible = dict(common, visibility="visible", view_id="visible", group_id="a", native_mask="native/m.png",
                           mask_mode="L", mask_pixels=int(np.count_nonzero(mask)),
                           mask_sha256=sha256(path.read_bytes()).hexdigest(), official_view_code="AK")
        cls.normal = dict(common, visibility="normal", view_id="normal", group_id="b", native_mask=None,
                          official_view_code="OK")
        pairs = [dict(pair_id="p0", visible_view_id="visible", normal_view_id="normal",
                      visible_group_id="a", normal_group_id="b", category="part", camera="C2")]
        files = {"design_images.jsonl": _jsonl(cls.root / "design_images.jsonl", [cls.visible, cls.normal]),
                 "design_pairs.jsonl": _jsonl(cls.root / "design_pairs.jsonl", pairs)}
        lock_path = cls.root / "summary.json"
        _json(lock_path, dict(files=files, dataset_revision="fixture-revision",
                              schema="realiad-automatic-questions-v1", design_pairs=1))
        cls.lock = sha256(lock_path.read_bytes()).hexdigest()
        rng = np.random.default_rng(23)
        cls.features = rng.standard_normal(editplan.FEATURE_SHAPE, dtype=np.float32)
        choices = {d: tuple(sorted(rng.choice(editplan.GRID.n, budget(editplan.GRID.n, d), replace=False)))
                   for d in editplan.DIVISORS}
        cls.uniform = {("uniform", d): rows for d, rows in choices.items()}
        cls.vs = {("visionselector", d): rows for d, rows in choices.items()}
        cls.s0 = {("s0", d): rows for d, rows in choices.items()}

    def build(self, image, mate, selections=None, rows=None):
        with patch.object(editplan, "DESIGN_SHA256", self.lock):
            return editplan.build(self.root, image, mate, self.features if rows is None else rows,
                                  self.uniform if selections is None else selections)

    def test_deduplicates_seeds_and_identical_starts_and_expands_every_arm(self):
        single = self.build(self.visible, self.normal)
        both = self.build(self.visible, self.normal, self.uniform | self.vs)
        all_starts = self.build(self.visible, self.normal, self.uniform | self.vs | self.s0)
        self.assertEqual(single["unique"], both["unique"])
        self.assertEqual(both["unique"], all_starts["unique"])
        self.assertEqual(all_starts["selectors"], list(editplan.SELECTORS))
        plan = json.loads(json.dumps(all_starts, allow_nan=False))
        expanded = list(editplan.expand(plan))
        self.assertEqual(len(expanded), len({(row["selector"], row["divisor"], row["name"], row["seed"],
                                               row["arm"]) for row in expanded}))
        self.assertEqual({row["path_id"] for row in expanded}, set(plan["unique"]))
        self.assertIsNone(plan["unique"]["full"])
        self.assertEqual({row["seed"] for row in expanded}, set(SEEDS))
        self.assertTrue(all(row["keep"] is None or row["keep"] == sorted(set(row["keep"])) for row in expanded))
        baseline = [row for row in expanded if row["name"] == "full-vs-original"]
        self.assertEqual(len(baseline), 3 * 2 * 3 * 2)
        self.assertEqual(len({row["path_id"] for row in baseline}), 3)
        for entry in plan["trace"]:
            self.assertEqual(entry["reason"] is None, bool(entry["arms"]))
            if entry["reason"] is None:
                anchor = set(plan["unique"][entry["anchor_path_id"]] or range(editplan.GRID.n))
                for arm in entry["arms"]:
                    keep = set(plan["unique"][arm["path_id"]])
                    self.assertEqual(arm["added"], sorted(keep - anchor))
                    self.assertEqual(arm["removed"], sorted(anchor - keep))

    def test_sham_uses_paired_geometry_and_keeps_its_actual_mask_empty(self):
        visible = self.build(self.visible, self.normal)
        normal = self.build(self.normal, self.visible)
        self.assertEqual(normal["regions"]["target"], [1, 25])
        self.assertEqual(normal["regions"]["target_order"], [25, 1])
        self.assertEqual(visible["regions"]["target_order"], normal["regions"]["target_order"])
        self.assertEqual(normal["regions"]["geometry_coverage"], visible["regions"]["coverage"])
        self.assertEqual(sum(normal["regions"]["coverage"]), 0)
        self.assertEqual(normal["regions"]["geometry_source"], "frozen-geometry")
        self.assertEqual(normal["regions"]["geometry_view_id"], "visible")
        self.assertEqual(normal["pair_id"], visible["pair_id"])
        self.assertEqual(normal["regions"]["protected"], [])
        self.assertTrue(all(row["reason"] == "missing-part-annotation" for row in normal["trace"]
                            if row["name"].endswith("-far")))

    def test_eligible_rates_keep_unplanned_methods_and_pair_denominators(self):
        visible = self.build(self.visible, self.normal, self.uniform | self.vs | self.s0)
        normal = self.build(self.normal, self.visible, self.uniform | self.vs)
        summary = editplan.aggregate((visible, normal))
        self.assertEqual(summary["view_count"], 2)
        baseline = next(row for row in summary["comparisons"]
                        if (row["visibility"], row["name"], row["divisor"]) == ("normal", "full-vs-original", 8))
        self.assertEqual(baseline["selectors"]["uniform"]["eligible_count"], 1)
        self.assertEqual(baseline["selectors"]["uniform"]["rate"], 1)
        self.assertEqual(baseline["selectors"]["s0"]["excluded_counts"], {"selector-not-planned": 1})
        self.assertEqual(baseline["common_eligible"], [])
        subset = editplan.aggregate((visible, normal), selectors=("uniform", "visionselector"))
        baseline = next(row for row in subset["comparisons"]
                        if (row["visibility"], row["name"], row["divisor"]) == ("normal", "full-vs-original", 8))
        self.assertEqual(baseline["common_eligible"], ["normal"])
        self.assertEqual(baseline["strata"][0]["common"], ["normal"])
        paired = next(row for row in subset["paired"] if (row["name"], row["divisor"], row["selector"])
                      == ("full-vs-original", 8, "visionselector"))
        self.assertEqual(paired["eligible_pair_ids"], ["p0"])
        self.assertEqual(paired["planned_pairs"], 1)
        with self.assertRaises(ValueError):
            editplan.aggregate((visible, visible))

    def test_refuses_changed_pair_invalid_features_and_out_of_order_starts(self):
        with self.assertRaisesRegex(ValueError, "exact locked"):
            self.build(self.visible, self.normal | {"group_id": "elsewhere"})
        with self.assertRaisesRegex(ValueError, "unchanged FP32"):
            self.build(self.visible, self.normal, rows=self.features[:, :-1])
        with self.assertRaisesRegex(ValueError, "both locked budgets"):
            self.build(self.visible, self.normal, selections={("uniform", 8): self.uniform["uniform", 8]})
        broken = self.uniform | {("uniform", 8): tuple(reversed(self.uniform["uniform", 8]))}
        with self.assertRaisesRegex(ValueError, "strictly raster-ordered"):
            self.build(self.visible, self.normal, selections=broken)

    def test_full_removal_is_per_view_and_seed_not_per_start(self):
        other = {("visionselector", divisor): tuple(range(budget(editplan.GRID.n, divisor)))
                 for divisor in editplan.DIVISORS}
        plan = self.build(self.visible, self.normal, self.uniform | other)
        full_edits_by_seed = {}
        for row in plan["trace"]:
            if row["name"] == "background-full-remove":
                self.assertIsNone(row["reason"])
                paths = {arm["name"]: arm["path_id"] for arm in row["arms"]}
                self.assertEqual(full_edits_by_seed.setdefault(row["seed"], paths), paths)
        self.assertEqual(set(full_edits_by_seed), set(SEEDS))
        self.assertGreater(len({edits["ordinary"] for edits in full_edits_by_seed.values()}), 1)


class EditorBoundaries(unittest.TestCase):
    def fixture(self, side, target):
        grid = Grid((side, side), (28 * side, 28 * side), (side, side))
        case = Case("view", "piece", "part", "C1", "design", "revision", "mask", "visible", "automatic-proxy", grid)
        mask = np.zeros(grid.source_hw, dtype=bool)
        mask.ravel()[list(target)] = True
        regions = defect_regions(case, mask, protected_questions=())
        features = np.random.default_rng(1).standard_normal((grid.n, 15))
        return regions, features

    def test_factorial_counts_the_total_slots_and_keeps_other_context_fixed(self):
        regions, features = self.fixture(24, (250, 251, 252))
        d = sorted(regions.target)
        c = sorted(regions.near1)
        held_else = {min(regions.near2)}
        fillers = sorted(regions.ordinary)
        for a, b in ((2, 2), (1, 3), (3, 2)):
            keep = set(d[:a] + c[:b]) | held_else
            keep.update(fillers[:72 - len(keep)])
            editor = Editor(regions, keep, features, divisor=8, selector="uniform")
            row = next(row for row in editor.comparisons(42) if row.name == "factorial-near1")
            if a + b > 4:
                self.assertEqual(row.reason, "factorial-shared-swap-cap-exceeded")
                continue
            self.assertIsNone(row.reason)
            self.assertEqual(len(row.matches), 4)
            for arm in row.arms:
                self.assertEqual(set(arm.keep) & regions.near2, held_else)
            neither = set(row.selected("neither"))
            self.assertFalse(neither & (regions.target | regions.near1))
            self.assertEqual(set(row.selected("d")) & regions.target, set(d[:a]))
            self.assertEqual(set(row.selected("c")) & regions.near1, set(c[:b]))

    def test_dose_records_true_zero_or_locked_context(self):
        regions, features = self.fixture(8, (0,))
        k = budget(regions.case.grid.n, 3)
        # Consume all same-stratum ordinary controls for border cell 1,
        # while leaving the corresponding inner-cell stratum available.
        border = {i for i in regions.ordinary if divmod(i, 8) in {(0, 3), (3, 0)}}
        locked = {1} | border
        fillers = [i for i in sorted(regions.ordinary, reverse=True) if i not in border]
        for keep, true_zero in ((set(fillers[:k]), True), (locked | set(fillers[:k - len(locked)]), False)):
            editor = Editor(regions, keep, features, divisor=3, selector="uniform")
            row = next(row for row in editor.comparisons(43) if row.name == "context-dose-near1")
            self.assertIsNone(row.reason)
            unique = {"full": None}
            orig = editplan._register(unique, row.original)
            trace = editplan._trace(row, regions, unique, orig)
            self.assertEqual(trace["true_zero_dose"], true_zero)
            self.assertEqual(trace["dose_offset"], len(trace["locked_context"]))
            self.assertEqual(dict(trace["actual_doses"])["dose-0"], 0 if true_zero else 1)


if __name__ == "__main__":
    unittest.main()
