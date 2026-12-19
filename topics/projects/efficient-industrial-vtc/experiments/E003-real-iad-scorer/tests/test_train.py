from dataclasses import replace
import hashlib
import unittest

import torch

from s0.capture import CachedView, TRAIN_GRID
from s0.geometry import MODEL_REVISION, WIDTH
from s0.manifest import DATASET_REVISION, ELIGIBLE, Manifest, View, hash_order, nested_samples
from s0.train import Recipe, fit, frequency_weight, learning_plans, smoke_plan, training_census


def digest(key):
    return hashlib.sha256(key.encode()).hexdigest()


def view(key, category="A", role="train", visibility="normal", **changes):
    return replace(
        View(key, key, category, role, digest(key), visibility, f"review-{key}",
             digest("mask-" + key) if visibility == "visible" else None),
        **changes,
    )


def manifest(views):
    return Manifest(
        [*views, view("held", "H", "held-out")],
        dataset_revision=DATASET_REVISION, training_categories=["A", "B"], held_out=["H"],
    )


def training_views():
    return [
        view("a1", visibility="visible"), view("a2"), view("a3", visibility="invisible"),
        view("a4", object_id="a1"), view("b1", "B", visibility="visible"),
        view("b2", "B"), view("b3", "B", visibility="invisible"),
        view("duplicate-b2", "B", source_sha256=digest("b2")),
        view("b4", "B", visibility="excluded"), view("calibration", role="calibration"),
    ]


def cache(view):
    cover = torch.zeros(TRAIN_GRID.n)
    if view.visibility == "visible":
        cover[0] = 0.01
    rows = torch.full((1, WIDTH), 0.03, dtype=torch.bfloat16).expand(TRAIN_GRID.n, -1)
    return CachedView(
        view.view_id, view.source_sha256, view.mask_sha256, MODEL_REVISION,
        DATASET_REVISION, TRAIN_GRID, rows, cover,
    )


class ManifestTests(unittest.TestCase):
    def test_same_object_duplicate_bytes_and_derivatives_cannot_cross_partitions(self):
        for leak in (
            view("leak", role="design", object_id="base"),
            view("leak", role="bank", source_sha256=digest("base")),
            view("leak", role="confirmation", related_ids=("base",)),
            view("leak", "H", "held-out", related_ids=("base",)),
        ):
            with self.subTest(leak=leak.role), self.assertRaisesRegex(ValueError, "cross split"):
                manifest([view("base"), view("b", "B"), leak])

    def test_invalid_and_conflicting_provenance_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "pinned Real-IAD"):
            Manifest(
                [view("a"), view("held", "H", "held-out")],
                dataset_revision="different", training_categories=["A"], held_out=["H"],
            )
        for invalid in (
            view("missing", related_ids=("absent",)),
            view("mislabeled", visibility="visible", source_sha256=digest("base")),
            view("mispart", "H", "train"),
            view("unlisted", "other"),
            view("base"),
        ):
            with self.subTest(view=invalid.view_id), self.assertRaises(ValueError):
                manifest([view("base"), view("benign", "B"), invalid])
        with self.assertRaisesRegex(ValueError, "image-specific"):
            View("v", "o", "A", "train", digest("v"), "visible", "review")
        with self.assertRaisesRegex(ValueError, "evidence"):
            View("v", "o", "A", "train", digest("v"), "invisible", "")
        checked = manifest([view("base"), view("b", "B"), view("skip", visibility="excluded")])
        for view_id in ("missing", "skip", "held"):
            with self.assertRaisesRegex(ValueError, "unavailable"):
                checked.require(view_id, "train")

    def test_transitive_groups_and_sampling_are_permutation_invariant(self):
        views = [
            *training_views(),
            view("a5", related_ids=("a4",)),
            view("a6", related_ids=("a5",)),
        ]
        checked = manifest(views)
        self.assertEqual(checked.groups["a1"], checked.groups["a6"])
        samples = nested_samples(checked, (6, 7, 9))
        self.assertEqual(samples, nested_samples(manifest(reversed(views)), (6, 7, 9)))
        self.assertEqual(samples[9][:7], samples[7])
        self.assertEqual(samples[9][:6], samples[6])
        self.assertEqual(len(set(checked.groups[k] for k in samples[9][:6])), 6)
        self.assertEqual(len(set(checked.views[k].source_sha256 for k in samples[9])), 9)
        for keys in samples.values():
            self.assertEqual({checked.views[key].category for key in keys}, {"A", "B"})
            self.assertTrue(all(checked.views[key].role == "train" for key in keys))
            self.assertNotIn("b4", keys)
        with self.assertRaisesRegex(ValueError, "insufficient"):
            nested_samples(checked, (10,))
        with self.assertRaisesRegex(ValueError, "missing strata"):
            nested_samples(checked, (1,))

    def test_reencoded_identical_rgb_groups_and_deduplicates_across_views(self):
        fingerprint = digest("decoded-a2")
        base = view("a2", rgb_sha256=fingerprint)
        leak = view("reencoded", "H", "held-out", rgb_sha256=fingerprint)
        with self.assertRaisesRegex(ValueError, "cross split"):
            manifest([base, view("b", "B"), leak])
        allowed = view("reencoded", rgb_sha256=fingerprint)
        specs = [item for item in training_views() if item.view_id != "a2"]
        checked = manifest([*specs, base, allowed])
        keys = nested_samples(checked, (7,))[7]
        self.assertEqual(checked.groups[base.view_id], checked.groups[allowed.view_id])
        self.assertEqual(len(set(keys) & {base.view_id, allowed.view_id}), 1)

    def test_strata_without_distinct_objects_stop_before_sampling(self):
        specs = [
            view("a1", visibility="visible"), view("a2", object_id="a1"),
            view("a3", visibility="invisible", object_id="a1"),
            view("b1", "B"),
        ]
        with self.assertRaisesRegex(ValueError, "independent objects"):
            nested_samples(manifest(specs), (4,))

    def test_cache_contract_rejects_identity_alignment_and_visibility_mismatch(self):
        base = view("base", visibility="visible")
        row = cache(base)
        row.validate(base, TRAIN_GRID)
        for invalid in (
            replace(row, view_id="different"),
            replace(row, source_sha256=digest("different")),
            replace(row, mask_sha256=digest("different")),
            replace(row, model_revision="different"),
            replace(row, dataset_revision="different"),
            replace(row, rows=row.rows[:-1]),
            replace(row, rows=row.rows.float()),
            replace(row, rows=row.rows.clone().requires_grad_()),
            replace(row, coverage=torch.zeros_like(row.coverage)),
        ):
            with self.assertRaises(ValueError):
                invalid.validate(base, TRAIN_GRID)


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.manifest = manifest(training_views())

    def load(self, key):
        return cache(self.manifest.views[key])

    def test_matched_epochs_equal_steps_and_training_reference(self):
        recipe = Recipe(batch_size=2, epochs=3, smoke_steps=4)
        plans = learning_plans(self.manifest, recipe=recipe, sizes=(6, 7))
        small, large, step = (plans[k] for k in ("small", "large", "large-equal-steps"))
        self.assertEqual((len(small.batches), len(large.batches), len(step.batches)), (9, 12, 9))
        self.assertEqual(large.batches[:len(step.batches)], step.batches)
        self.assertEqual(small.sample_ids, large.sample_ids[:len(small.sample_ids)])
        self.assertEqual(small.weight_ids, small.sample_ids)
        self.assertEqual(large.weight_ids, small.sample_ids)
        self.assertEqual(step.weight_ids, small.sample_ids)
        self.assertEqual(len(set(sum(step.batches, ()))), len(step.sample_ids))
        self.assertEqual(frequency_weight(self.manifest, self.load, small),
                         frequency_weight(self.manifest, self.load, large))
        for i in range(recipe.epochs):
            small_epoch = sum(small.batches[3 * i : 3 * i + 3], ())
            large_epoch = sum(large.batches[4 * i : 4 * i + 4], ())
            self.assertEqual(tuple(key for key in large_epoch if key in small.sample_ids), small_epoch)
        smoke = smoke_plan(self.manifest, recipe=recipe, size=6)
        self.assertEqual(len(smoke.batches), 4)
        weight = frequency_weight(self.manifest, self.load, smoke)
        self.assertEqual(weight.weight, 20)
        self.assertEqual(weight.positive + weight.negative, TRAIN_GRID.n * 6)

    def test_fit_updates_head_once_with_repeatable_initialization(self):
        plan = smoke_plan(
            self.manifest, recipe=Recipe(batch_size=1, smoke_steps=6), size=6,
        )
        weight = frequency_weight(self.manifest, self.load, plan)
        rng = torch.random.get_rng_state().clone()
        results = [
            fit(self.manifest, self.load, plan, weight, "pointwise", device=torch.device("cpu"), stop_at=1)
            for _ in range(2)
        ]
        torch.testing.assert_close(torch.random.get_rng_state(), rng)
        first, second = results
        self.assertEqual(first.batches, plan.batches)
        self.assertEqual(first.step_losses, second.step_losses)
        self.assertEqual(len(first.step_losses), 1)
        self.assertTrue(torch.isfinite(torch.tensor(first.step_losses)).all())
        self.assertFalse(first.head.training)
        for p, q in zip(first.head.parameters(), second.head.parameters(), strict=True):
            torch.testing.assert_close(p, q, rtol=0, atol=0)
        with torch.random.fork_rng(devices=[]):
            from s0.head import S0Head

            torch.random.default_generator.manual_seed(plan.recipe.seed)
            initial = S0Head("pointwise").state_dict()
        self.assertTrue(any(not torch.equal(p, initial[k]) for k, p in first.head.state_dict().items()))

    def test_held_out_leakage_and_invalid_frequency_fail_before_loading(self):
        plan = smoke_plan(self.manifest, recipe=Recipe(smoke_steps=1), size=6)

        def never(_):
            self.fail("cache read before validation")

        bad = replace(plan, weight_ids=(*plan.weight_ids, "held"))
        with self.assertRaisesRegex(ValueError, "weighting reference"):
            frequency_weight(self.manifest, never, bad)
        weight = frequency_weight(self.manifest, self.load, plan)
        with self.assertRaisesRegex(ValueError, "weighting reference"):
            fit(self.manifest, never, bad, weight, "pointwise", device=torch.device("cpu"))
        with self.assertRaisesRegex(ValueError, "disagrees"):
            fit(
                self.manifest, self.load, plan, replace(weight, weight=weight.weight + 1),
                "pointwise", device=torch.device("cpu"),
            )
        negative = manifest([view("a"), view("b", "B")])
        with self.assertRaisesRegex(ValueError, "visible-positive"):
            smoke_plan(negative, recipe=Recipe(smoke_steps=1), size=2)
        truncated = replace(plan, batches=((plan.sample_ids[0],),))
        with self.assertRaisesRegex(ValueError, "schedule"):
            training_census(self.manifest, never, truncated)

    def test_verified_normal_and_visible_support_training_without_invisible_views(self):
        checked = manifest([
            view("a-defect", visibility="visible"), view("a-normal"),
            view("a-unverified", visibility="excluded"),
            view("b-defect", "B", visibility="visible"), view("b-normal", "B"),
        ])
        plan = smoke_plan(checked, recipe=Recipe(smoke_steps=1), size=4)
        census = training_census(checked, lambda key: cache(checked.views[key]), plan)
        self.assertEqual(census.visibility_absent, ("invisible",))
        self.assertEqual({row.visibility for row in census.strata}, {"normal", "visible"})
        self.assertGreater(census.positive, 0)
        self.assertGreater(census.negative, 0)
        self.assertNotIn("a-unverified", census.view_ids)
        all_visible = manifest([
            view("a-defect", visibility="visible"), view("b-defect", "B", visibility="visible")
        ])
        with self.assertRaisesRegex(ValueError, "verified-negative"):
            smoke_plan(all_visible, recipe=Recipe(smoke_steps=1), size=2)

    def test_cached_labels_validate_actual_arm_before_updates(self):
        plan = smoke_plan(self.manifest, recipe=Recipe(smoke_steps=1), size=6)
        seen = []

        def missing_defect(key):
            seen.append(key)
            record = self.load(key)
            return replace(record, coverage=torch.zeros(TRAIN_GRID.n))

        with self.assertRaisesRegex(ValueError, "contradicts"):
            training_census(self.manifest, missing_defect, plan)
        self.assertTrue(seen)
        self.assertTrue(all(key in plan.sample_ids for key in seen))

    def test_adversarial_object_dedup_keeps_positive_small_arm_and_small_only_weight(self):
        categories = []
        for i in range(1000):
            cat = f"C{i}"
            if hash_order(42, cat, "invisible") < hash_order(42, cat, "visible"):
                categories.append(cat)
            if len(categories) == 24:
                break
        records = [view("held", "unseen", "held-out")]
        prior_independent_visibility = []
        for cat in categories:
            states = {
                state: sorted(
                    (f"{cat}-{state}-{i}" for i in range(32)),
                    key=lambda key: hash_order(42, "view", key),
                )
                for state in ("visible", "invisible")
            }
            for i, (positive, negative) in enumerate(zip(states["visible"], states["invisible"], strict=True)):
                group = f"{cat}-object-{i}"
                records.extend((
                    view(positive, cat, visibility="visible", object_id=group),
                    view(negative, cat, visibility="invisible", object_id=group),
                ))
                # The old primary pass encountered each tied object's invisible view first.
                prior_independent_visibility.append("invisible")
            records.append(view(f"{cat}-normal", cat))
            prior_independent_visibility.append("normal")
        self.assertGreaterEqual(len(prior_independent_visibility), 512)
        self.assertNotIn("visible", prior_independent_visibility)
        checked = Manifest(
            records, dataset_revision=DATASET_REVISION, training_categories=categories, held_out=["unseen"],
        )
        plans = learning_plans(checked)
        small, large = plans["small"], plans["large"]
        seen = set()

        def loader(key):
            seen.add(key)
            return cache(checked.views[key])

        audit = training_census(checked, loader, small)
        self.assertEqual(seen, set(small.sample_ids))
        self.assertEqual(audit.groups, 512)
        self.assertGreater(audit.positive, 0)
        self.assertGreater(audit.negative, 0)
        self.assertEqual({(entry.category, entry.visibility) for entry in audit.strata},
                         {(cat, state) for cat in categories for state in ELIGIBLE})
        by_stratum = {(row.category, row.visibility): row.views for row in audit.strata}
        for cat in categories:
            self.assertLessEqual(abs(by_stratum[cat, "visible"] - by_stratum[cat, "invisible"]), 1)
        self.assertEqual(small.sample_ids, large.sample_ids[:512])
        self.assertEqual(audit.weight.view_ids, small.sample_ids)
        seen.clear()
        large_audit = training_census(checked, loader, large)
        self.assertEqual(seen, set(large.sample_ids))
        self.assertEqual(large_audit.groups, len(prior_independent_visibility))
        self.assertGreater(large_audit.positive, audit.positive)
        self.assertEqual(large_audit.weight, audit.weight)
