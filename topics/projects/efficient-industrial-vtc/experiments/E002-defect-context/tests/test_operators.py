from dataclasses import replace
from types import SimpleNamespace
import unittest

import numpy as np

from diagnostics.geometry import Case, Grid, defect_regions, indices, normal_regions
from diagnostics.operators import Editor, SEEDS, budget, host_keep


GRID = Grid((16, 16), (448, 448), (16, 16))


def fixture(*, annotated=True, normal_grid=True):
    case = Case("view-1", "piece-1", "part", "front", "design", "fixture", "fixture:mask-alignment",
                "visible", "annotated" if annotated else "automatic-proxy", GRID)
    mask = np.zeros(GRID.source_hw, dtype=bool)
    mask[8, 8:10] = True
    fields = dict(protected_questions=("rel", "structure"),
                  protected_by_question={"rel": (136, 140), "structure": (140, 214)}, far=(34, 35),
                  confirmed_normal=tuple(np.flatnonzero(~mask.ravel())) if normal_grid else None)
    regions = defect_regions(case, mask, **(fields if annotated else {"protected_questions": ()}))
    features = np.zeros((GRID.n, 2))
    features[:, 1] = 1
    features[::4] = [1, 0]
    features[137] = [1, 0]
    original = frozenset(i for i in range(GRID.n) if i % 3 == 0 and i in regions.ordinary)
    original |= {136, 135, 34, 140, 214}
    original = frozenset(sorted(original)[:budget(GRID.n, 3)])
    candidates = sorted(regions.ordinary - original)
    original |= set(candidates[:budget(GRID.n, 3) - len(original)])
    return case, mask, features, original, regions


def make_editor(regions, original, features, *, divisor=3, selector="uniform"):
    return Editor(regions, original, features, divisor=divisor, selector=selector)


def without_defect(original, regions):
    ordinary = sorted(regions.ordinary - original)
    return (original - regions.target) | set(ordinary[:len(original & regions.target)])


def arms(comparison):
    return {arm.name: frozenset(arm.keep) for arm in comparison.arms}


class GeometryTests(unittest.TestCase):
    def test_exact_area_preserves_a_single_pixel_crossing_merger_boundaries(self):
        grid = Grid((3, 5), (56, 84), (2, 3))
        mask = np.zeros((3, 5), dtype=bool)
        mask[1, 1] = True
        area = grid.coverage(mask)
        np.testing.assert_allclose(area, [2 / 15, 1 / 15, 0, 2 / 15, 1 / 15, 0])
        self.assertAlmostEqual(area.mean(), mask.mean())
        self.assertEqual(grid.coverage(np.ones_like(mask)).tolist(), [1.] * 6)
        with self.assertRaises(ValueError):
            grid.coverage(mask.astype("uint8"))
        with self.assertRaises(ValueError):
            grid.coverage(mask.T)
        with self.assertRaises(ValueError):
            Grid((3, 5), (55, 84), (2, 3))

    def test_regions_protect_union_and_reject_unverified_inputs(self):
        case, mask, _, _, r = fixture()
        self.assertEqual(r.target, {136, 137})
        self.assertEqual(len(r.near1), 10)
        self.assertTrue(r.near1.isdisjoint(r.near2))
        self.assertTrue(r.context.isdisjoint(r.target))
        self.assertEqual(r.protected, {136, 140, 214})
        self.assertTrue(r.protected & r.target)
        with self.assertRaises(ValueError):
            replace(case, eligibility_ref="")
        with self.assertRaises(ValueError):
            replace(case, split="train")
        with self.assertRaises(ValueError):
            defect_regions(case, None, protected_questions=())
        with self.assertRaises(ValueError):
            defect_regions(case, np.zeros_like(mask), protected_questions=())
        with self.assertRaises(ValueError):
            defect_regions(replace(case, visibility="invisible"), mask, protected_questions=())
        with self.assertRaises(ValueError):
            defect_regions(case, mask, protected_questions=None)
        with self.assertRaises(ValueError):
            defect_regions(case, mask, protected_questions=("structure",), far=())
        with self.assertRaises(ValueError):
            defect_regions(case, mask, protected_questions=())
        with self.assertRaises(ValueError):
            defect_regions(case, mask, protected_questions=(), far=(137,))
        with self.assertRaises(ValueError):
            defect_regions(case, mask, protected_questions=(), far=(), confirmed_normal=(137,))

    def test_normal_sham_requires_verified_peer_or_frozen_geometry(self):
        case, mask, _, _, r = fixture()
        normal = replace(case, image="normal-view", piece="other-piece", visibility="normal")
        kwargs = dict(sham_cells=(56, 57), geometry_ref="fixture:correspondence",
                      protected_questions=(), far=())
        zero = np.zeros_like(mask)
        paired = normal_regions(normal, zero, matched=r, **kwargs)
        self.assertEqual(paired.target, {56, 57})
        self.assertEqual(sum(paired.coverage), 0)
        self.assertEqual(paired.geometry_source, "matched-correspondence")
        self.assertEqual(paired.matched_image, case.image)
        fallback = normal_regions(normal, zero, **kwargs)
        self.assertEqual(fallback.geometry_source, "frozen-geometry")
        self.assertIsNone(fallback.matched_image)
        with self.assertRaises(ValueError):
            normal_regions(replace(normal, view="rear"), zero, matched=r, **kwargs)
        with self.assertRaises(ValueError):
            normal_regions(replace(normal, split="sealed-review"), zero, matched=r, **kwargs)
        with self.assertRaises(ValueError):
            normal_regions(replace(normal, piece=case.piece), zero, matched=r, **kwargs)
        with self.assertRaises(ValueError):
            normal_regions(normal, mask, **kwargs)
        with self.assertRaises(ValueError):
            normal_regions(normal, zero, **(kwargs | {"geometry_ref": ""}))


class SwapTests(unittest.TestCase):
    def setUp(self):
        self.case, self.mask, self.features, self.original, self.regions = fixture()
        self.editor = make_editor(self.regions, self.original, self.features)
        self.rows = {x.name: x for x in self.editor.comparisons(42)}

    def test_defect_add_shares_removals_and_respects_matching(self):
        comparison = self.rows["defect-add"]
        selected = arms(comparison)
        self.assertEqual(selected["target"] - self.original, {137})
        self.assertEqual(self.original - selected["target"], self.original - selected["ordinary"])
        for match in comparison.matches:
            self.assertEqual(self.editor.location[match.target], self.editor.location[match.ordinary])
        for remaining in selected.values():
            self.assertEqual(remaining & self.regions.protected, self.original & self.regions.protected)
        self.assertEqual(len(selected["target"]), len(self.original))

    def test_defect_remove_records_protection_and_all_feasible_removals(self):
        self.assertIsNotNone(self.rows["defect-remove"].reason)
        features = self.features.copy()
        feature_set = (self.original - {min(self.original & self.regions.ordinary)}) | {137}
        editor = make_editor(self.regions, feature_set, features)
        comparison = {x.name: x for x in editor.comparisons(43)}["defect-remove"]
        selected = arms(comparison)
        self.assertTrue(comparison.matches)
        self.assertEqual(feature_set - selected["target"], {137})
        self.assertEqual(selected["target"] - feature_set, selected["ordinary"] - feature_set)
        trace = comparison.trace(self.regions)
        self.assertEqual(trace["arms"][0]["target_remove_fraction"], 0.5)
        self.assertIn(136, selected["target"])

    def test_context_dose_is_nested_and_retains_other_families(self):
        comparison = self.rows["context-dose-near1"]
        selected = arms(comparison)
        self.assertIsNone(comparison.reason)
        m = len(comparison.matches)
        self.assertEqual(set(selected), {f"dose-{j}" for j in (0, 1, (m + 1) // 2, m)})
        for dose in sorted({0, 1, (m + 1) // 2, m}):
            keep = selected[f"dose-{dose}"]
            self.assertEqual(len(keep), len(self.original))
            self.assertEqual(keep & self.regions.target, self.original & self.regions.target)
            self.assertEqual(keep & (self.regions.near2 | self.regions.far | self.regions.protected),
                             self.original & (self.regions.near2 | self.regions.far | self.regions.protected))
            self.assertEqual(keep & {p.target for p in comparison.matches},
                             {p.target for p in comparison.matches[:dose]})
            self.assertEqual(keep & {p.ordinary for p in comparison.matches},
                             {p.ordinary for p in comparison.matches[dose:]})

    def test_factorial_never_removes_protected_target_and_holds_the_base_fixed(self):
        blocked = self.rows["factorial-near1"]
        self.assertEqual(blocked.reason, "cannot-create-unprotected-absent-factor")
        selected = without_defect(self.original, self.regions)
        comparison = {x.name: x for x in make_editor(self.regions, selected, self.features).comparisons(42)}[
            "factorial-near1"]
        a = arms(comparison)
        self.assertEqual(set(a), {"neither", "d", "c", "both"})
        d = a["d"] - a["neither"]
        c = a["c"] - a["neither"]
        self.assertTrue(d and c and d <= self.regions.target and c <= self.regions.near1)
        self.assertTrue(d.isdisjoint(c))
        self.assertEqual(a["both"], (a["d"] & a["c"]) | d | c)
        self.assertFalse(a["neither"] & (self.regions.target | self.regions.near1))
        self.assertTrue(all(len(keep) == len(selected) for keep in a.values()))

    def test_background_pairs_use_shared_fillers_and_compare_separate_lengths(self):
        editor = self.editor
        for name in ("background-remove", "background-reverse",
                     "background-full-remove", "background-short-add"):
            comparison = self.rows[name]
            a = arms(comparison)
            self.assertTrue(comparison.matches, msg=name)
            b, ordinary = editor._ends(comparison.matches)
            self.assertTrue(b <= set(editor.b))
            self.assertTrue(ordinary <= editor.b_controls)
            for match in comparison.matches:
                self.assertEqual(editor.b_strata[match.target], editor.b_strata[match.ordinary])
                self.assertGreater(match.cosine_gap, 0)
            if name.endswith("remove"):
                self.assertEqual(a["high-similarity"] | b, a["ordinary"] | ordinary)
            else:
                self.assertEqual(a["high-similarity"] - b, a["ordinary"] - ordinary)
            target_n = {"background-full-remove": GRID.n - len(b),
                        "background-short-add": len(self.original) + len(b)}.get(name, len(self.original))
            self.assertTrue(all(len(keep) == target_n for keep in a.values()))
            self.assertTrue(all((keep & self.regions.protected)
                                == (set(comparison.anchor) & self.regions.protected) for keep in a.values()))
            if name == "background-reverse":
                self.assertEqual(b, {p.target for p in self.rows["background-remove"].matches})
                self.assertEqual(a["high-similarity"], self.original)

    def test_scope_and_determinism(self):
        for seed in SEEDS:
            self.assertEqual(make_editor(self.regions, tuple(reversed(sorted(self.original))),
                                    self.features).comparisons(seed), self.editor.comparisons(seed))
        _, _, features, original, regions = fixture(normal_grid=False)
        rows = make_editor(regions, original, features).comparisons(42)
        self.assertTrue(all(row.reason == "confirmed-normal-grid-missing" for row in rows
                            if row.name.startswith("background")))
        _, _, features, original, regions = fixture(annotated=False)
        self.assertTrue(make_editor(regions, original, features).b)
        features[136] = 0
        self.assertEqual(make_editor(regions, original, features).b_reason, "zero-norm-target-feature")
        with self.assertRaises(ValueError):
            self.editor.comparisons(0)
        with self.assertRaises(ValueError):
            indices((True,), GRID.n)
        with self.assertRaises(ValueError):
            make_editor(regions, (5, 5), features)
        with self.assertRaises(ValueError):
            make_editor(regions, original, np.repeat(np.nan, GRID.n).reshape(GRID.n, 1))

    def test_equal_cosines_do_not_define_interference(self):
        features = np.tile([1., 0.], (GRID.n, 1))
        tied = make_editor(self.regions, self.original, features).comparisons(42)
        bg = [row for row in tied if row.name.startswith("background")]
        self.assertEqual(len(bg), 4)
        self.assertTrue(all(row.reason == "no-strict-background-score-separation" for row in bg))

        features[5] = [0., 1.]
        partially_tied = make_editor(self.regions, self.original, features).comparisons(42)
        full_remove = next(row for row in partially_tied if row.name == "background-full-remove")
        self.assertEqual([p.ordinary for p in full_remove.matches], [5])
        self.assertEqual(full_remove.matches[0].cosine_gap, 1.)

    def test_budget_must_match_actual_short_input(self):
        with self.assertRaises(ValueError):
            make_editor(self.regions, self.original, self.features, divisor=8)
        with self.assertRaises(ValueError):
            make_editor(self.regions, self.original - {min(self.original)}, self.features)

    def test_uneven_pool_invariants_on_both_plan_budgets(self):
        rng = np.random.default_rng(3)
        grid = Grid((24, 24), (672, 672), (24, 24))
        case = replace(self.case, grid=grid, annotation="automatic-proxy")
        for k, divisor in ((72, 8), (192, 3)):
            for _ in range(8):
                mask = np.zeros(grid.source_hw, dtype=bool)
                mask.ravel()[rng.choice(grid.n, size=5, replace=False)] = True
                regions = defect_regions(case, mask, protected_questions=())
                initial = rng.choice(grid.n, size=k, replace=False)
                editor = make_editor(regions, initial, rng.normal(size=(grid.n, 7)), divisor=divisor)
                for seed in SEEDS:
                    for row in editor.comparisons(seed):
                        self.assertEqual(bool(row.arms), not bool(row.reason))
                        for arm in row.arms:
                            self.assertEqual(arm.keep, tuple(sorted(set(arm.keep))))
                            expected = k
                            if row.name == "background-full-remove":
                                expected = grid.n - len(row.matches)
                            elif row.name == "background-short-add":
                                expected = k + len(row.matches)
                            self.assertEqual(len(arm.keep), expected)

    def test_host_keep_static_contract_uses_original_positions(self):
        import torch

        grid = Grid((10, 20), (56, 84), (2, 3))
        p = SimpleNamespace(shape=grid.shape, query=torch.empty((6, 5)), ref_n=0,
                            grid=[[1, 4, 6]], qpos=torch.arange(10, 16))
        keep = host_keep(p, grid, (1, 4, 5))
        self.assertEqual(p.qpos[keep].tolist(), [11, 14, 15])
        self.assertEqual(keep.dtype, torch.long)
        self.assertEqual(keep.device.type, "cpu")
        self.assertIsNone(host_keep(p, grid, tuple(range(6))))
        with self.assertRaises(ValueError):
            host_keep(p, grid, (4, 1, 5))
        p.ref_n = 6
        with self.assertRaises(ValueError):
            host_keep(p, grid, (1, 4, 5))


if __name__ == "__main__":
    unittest.main()
