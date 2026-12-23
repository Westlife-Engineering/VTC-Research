"""Synthetic tests of seed, replay, and same-view denominators for the D analysis."""
from copy import deepcopy
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from diagnostics.effects import COMPARISONS, DEFECT
from diagnostics.editplan import DIVISORS
from diagnostics.operators import SEEDS
from diagnostics.panel import replay_plan
from residual_effects import HEADS, MAX_CSV_BYTES, export
from test_effects import _result


def fixture(index, visibility, head):
    """One view with equal budgets and controlled, seed-specific D edits."""
    visible = visibility == "visible"
    view_id = f"sensitive-image-{visibility}-{index}"
    mate_id = f"sensitive-image-{'normal' if visible else 'visible'}-{index}"
    target = {1, 2, 3}
    weights = [int(i in target) for i in range(576)]
    plan = {
        "view_id": view_id, "mate_view_id": mate_id, "pair_id": f"sensitive-pair-{index}",
        "image_sha256": "rgb", "feature_sha256": "merger", "cohort_sha256": "fixture",
        "case": dict(visibility=visibility, split="design", piece=f"sensitive-piece-{view_id}", category="part",
                     view="C1", grid={"shape": (24, 24)}),
        "pair": {"visible_area_bin": "tiny"},
        "regions": dict(target=sorted(target), protected=[], geometry_source=None if visible else "frozen-geometry",
                        geometry_view_id=view_id if visible else mate_id,
                        geometry_sensitivity=None if visible else "paired-view-grid-without-part-registration",
                        coverage=weights if visible else [0] * 576, geometry_coverage=weights),
        "seeds": SEEDS, "starts": [], "trace": [], "unique": {"full": None},
    }
    treated = {}
    for divisor in DIVISORS:
        size = 576 // divisor
        hits = {1, 3} if head == "local" else {1, 2}
        keep = hits | set(range(100, 100 + size - len(hits)))
        original = f"original-{divisor}"
        plan["starts"].append(dict(selector="s0", divisor=divisor, path_id=original))
        plan["unique"][original] = sorted(keep)
        for name in COMPARISONS:
            for i, seed in enumerate(SEEDS):
                row = dict(selector="s0", divisor=divisor, name=name, seed=seed, original_path_id=original,
                           full_path_id="full", reason="fixture-exclusion", arms=[])
                plan["trace"].append(row)
                if name not in DEFECT or (index == 3 and head == "global"):
                    continue
                filler = {400 + 4 * i, 401 + 4 * i}
                if name == "defect-remove":
                    # In this view two heads have the same pooled dose yet different per-seed doses.
                    m = (1, 2, 1)[i] if index == 1 and head == "local" else (2, 1, 1)[i] if index == 1 else 2
                    target_edit = sorted(hits)[:m]
                    ordinary_edit = list(range(100 + 2*i, 100 + 2*i + m))
                    add = set(sorted(filler)[:m])
                    with_target = (keep - set(target_edit)) | add
                    with_control = (keep - set(ordinary_edit)) | add
                else:
                    m = 1
                    target_edit = sorted(target - hits)
                    ordinary_edit = [min(filler)]
                    common = keep - {100 + i}
                    with_target = common | set(target_edit)
                    with_control = common | set(ordinary_edit)
                row.update(k=size, m=m, stratum=dict(intervention_rows=size), reason=None, actual_doses=[],
                           matches=[dict(target=t, ordinary=o) for t, o in zip(target_edit, ordinary_edit, strict=True)])
                for arm, changed in (("target", with_target), ("ordinary", with_control)):
                    path = f"{divisor}-{name}-{seed}-{arm}"
                    row["arms"].append(dict(name=arm, path_id=path))
                    plan["unique"][path] = sorted(changed)
                    if arm == "target" and name == "defect-remove":
                        treated[path] = i
    questions = []
    kinds = ("binary",) if not visible else ("binary", "type") if index == 2 else ("binary", "type", "location")
    for kind in kinds:
        binary = kind == "binary"
        labels = ("Yes", "No") if binary else ("A", "B")
        truth = ("Yes" if visible else "No") if binary else "A"
        results = {}
        for path, keep in plan["unique"].items():
            if binary:
                positive = treated.get(path) == 0 and head == "pointwise"
                raw, score = ("Yes", 1.) if positive else ("No", -1.)
            else:
                wrong = path in treated and (head == "local" or head == "pointwise" and treated[path] == 0)
                raw, score = ("B", -1.) if wrong else ("A", 1.)
            results[path] = _result(keep, (24, 24), labels, raw, score)
        repeats = {path: [deepcopy(results[path]) for _ in range(3)]
                   for path in replay_plan(plan, results, labels, 0., 0.)["paths"]}
        if index == 0 and kind == "location" and head == "local":
            repeats["8-defect-remove-42-target"][1]["raw_response"] = "A"
        questions.append(dict(question_id=f"sensitive-question-{view_id}-{kind}", kind=kind, labels=labels,
                              truth=truth, answers=results, replays=repeats))
    return dict(plan=plan, questions=questions, category="part", micro=False)


def row(root, table, **matches):
    with (root / f"{table}.csv").open(newline="", encoding="utf-8") as stream:
        records = [r for r in csv.DictReader(stream) if all(r[k] == str(v) for k, v in matches.items())]
    if len(records) != 1:
        raise AssertionError(f"Expected one {table} row for {matches}, got {len(records)}")
    return records[0]


def triples():
    for index in range(4):
        for visibility in ("visible", "normal"):
            yield {head: fixture(index, visibility, head) for head in HEADS}


class ResidualEffectsTests(unittest.TestCase):
    def test_covered_pools_replays_corrected_images_and_paired_intervals(self):
        with TemporaryDirectory() as folder:
            output = Path(folder)
            summary = export(triples(), 0., 0., output)
            self.assertEqual(summary["views_by_visibility"], {"normal": 4, "visible": 4})
            self.assertTrue(all(path.stat().st_size <= MAX_CSV_BYTES
                                and "sensitive-" not in path.read_text() for path in output.iterdir()))
            base = dict(k=72, comparison="defect-remove", visibility="visible")
            coverage = row(output, "d-coverage", **base, head="pointwise", category="all")
            self.assertEqual([int(coverage[field]) for field in (
                "eligible", "common_editable", "common_same_swaps", "common_different_swaps",
                "all_target_rows_removed", "partial_target_removal")], [4, 3, 2, 1, 3, 1])
            global_coverage = row(output, "d-coverage", **base, head="global", category="part")
            self.assertEqual(int(global_coverage["candidate_unmatched"]), 1)
            filters = dict(**base, pool="common-editable", removal_scope="all-matched", kind="location")
            counts = row(output, "d-task-coverage", **filters, head="pointwise")
            self.assertEqual([int(counts[k]) for k in ("edit_eligible", "missing_truth", "comparable", "stable")],
                             [3, 1, 2, 1])
            results = dict(**filters, contrast="target-vs-ordinary", metric="correct_strict")
            effect = row(output, "d-visible-choices", **results, head="pointwise", phase="first")
            self.assertAlmostEqual(float(effect["delta"]), -1/3)
            self.assertAlmostEqual(float(effect["right_to_wrong_eq"]), 2/3)
            paired = row(output, "d-paired-head-differences", **results, head="local", phase="first")
            self.assertEqual((int(paired["n"]), int(paired["bootstrap_draws"])), (2, 2000))
            for field in ("difference", "ci95_lo", "ci95_hi"):
                self.assertAlmostEqual(float(paired[field]), -2/3)
            stable = row(output, "d-paired-head-differences", **results, head="local", phase="stable")
            self.assertEqual((int(stable["n"]), int(stable["bootstrap_draws"])), (1, 0))
            original = row(output, "d-visible-detection", k=72, comparison="defect-remove", visibility="visible",
                           pool="available", removal_scope="all-matched", kind="binary", head="pointwise",
                           contrast="target-vs-original", phase="first", metric="alarm_tau")
            self.assertAlmostEqual(float(original["wrong_to_right_eq"]), 4/3)
            sham = row(output, "d-normal-sham-alarms", k=72, comparison="defect-remove", visibility="normal",
                       pool="available", removal_scope="all-matched", kind="binary", head="pointwise",
                       contrast="target-vs-original", phase="first", metric="alarm_tau")
            self.assertEqual(sham["geometry"], "paired-sham-raster")
            self.assertAlmostEqual(float(sham["new_alarm_eq"]), 4/3)
            self.assertAlmostEqual(float(sham["right_to_wrong_eq"]), 4/3)

    def test_rejects_mismatched_features_and_false_sham_geometry(self):
        members = next(triples())
        with TemporaryDirectory() as folder:
            output = Path(folder)
            members["local"]["plan"]["feature_sha256"] = "different"
            with self.assertRaisesRegex(ValueError, "merger features"):
                export(iter([members]), 0., 0., output)
            self.assertEqual(list(output.iterdir()), [])
            members = {head: fixture(0, "normal", head) for head in HEADS}
            for item in members.values():
                item["plan"]["regions"]["geometry_view_id"] = item["plan"]["view_id"]
            with self.assertRaisesRegex(ValueError, "paired sham raster"):
                export(iter([members]), 0., 0., output)


if __name__ == "__main__":
    unittest.main()
