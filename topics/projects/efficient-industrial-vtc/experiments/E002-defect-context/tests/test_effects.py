"""Synthetic answer records exercise E002 pairing and replay statistics."""
from copy import deepcopy
import gzip
from itertools import combinations
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from diagnostics import editplan
from diagnostics.effects import COMPARISONS, analyze
from diagnostics.effects_reads import parsed
from diagnostics.effects_stats import Outcome, View, pair, summarize
from diagnostics.operators import SEEDS, budget
from diagnostics.panel import replay_plan

import test_editplan


def _load(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def _row(rows, **fields):
    relevant = [row for row in rows if all(row[key] == value for key, value in fields.items())]
    if len(relevant) != 1:
        raise AssertionError(f"{fields}: {len(relevant)} rows")
    return relevant[0]


def _result(keep, shape, labels, raw, score):
    binary = labels == ("Yes", "No")
    n, k = shape[0] * shape[1], shape[0] * shape[1] if keep is None else len(keep)
    options = [9454, 2753] if binary else [32, 33]
    ids = [1000 + sum(raw.encode()), 151645]
    result = dict(raw_response=raw, generated_ids=ids, first_id=ids[0], nt=len(ids), stop="eos",
                  option_ids=options, option_logits=[score, 0.], projection="last",
                  n=n, k=k, grid=[[1, shape[0] * 2, shape[1] * 2]], length=k + 12, text_n=12, reference_n=0,
                  selected=keep, selected_sha=None if keep is None else repr(keep),
                  visual_hash="visual", input_hash="input", pre_position_hash="pre", position_hash=repr(keep))
    if binary:
        result.update(yes=score - 20., no=-20.)
        result["s"] = result["yes"] - result["no"]
    return result


def _item(index, visibility, *, both=True, dose_varies=False):
    selectors = ("uniform", "visionselector") if both else ("uniform",)
    view_id = f"{visibility}-{index}"
    shape = (4, 6)
    n = shape[0] * shape[1]
    plan = dict(
        schema=editplan.SCHEMA, view_id=view_id, pair_id=f"pair-{index}", cohort_sha256="synthetic",
        design_pair_count=4, code_sha256={"editplan.py": "fixture"}, annotation_gaps={"joint": "manual-pending"},
        seeds=SEEDS, selectors=selectors,
        case=dict(image=view_id, piece=f"piece-{view_id}", category="widget", view="C1", visibility=visibility,
                  split="design", revision="fixture", annotation="automatic-proxy", grid={"shape": shape}),
        pair=dict(pair_id=f"pair-{index}", category="widget", camera="C1",
                  visible_view_id=f"visible-{index}", normal_view_id=f"normal-{index}",
                  visible_group_id=f"piece-visible-{index}", normal_group_id=f"piece-normal-{index}",
                  visible_area_bin="larger" if index % 2 else "tiny"),
        regions={"geometry_coverage": [1.] + [0.] * (n - 1)},
    )
    unique, tag, starts, trace = {"full": None}, {"full": ("full", 0)}, [], []
    candidates = {size: combinations(range(n), size) for size in range(1, n)}

    def register(note, size):
        path = "r-" + str(len(unique))
        unique[path] = list(next(candidates[size]))
        tag[path] = note
        return path

    for selector in selectors:
        for divisor in editplan.DIVISORS:
            k = budget(n, divisor)
            original = register(("original", 0), k)
            starts.append(dict(selector=selector, divisor=divisor, path_id=original))
            for name in COMPARISONS:
                for seed in SEEDS:
                    absent = name not in {"full-vs-original", "defect-add", "defect-remove", "factorial-near1",
                                           "context-dose-near1", "background-remove", "background-reverse",
                                           "background-short-add", "background-full-remove"}
                    arms, doses, factor = [], [], {}
                    actual_k, m = k, 0
                    if name == "full-vs-original":
                        labels_paths = [("original", original)]
                    elif name == "context-dose-near1":
                        offset = 1 + int(dose_varies and seed == 44)
                        doses = [("dose-0", offset), ("dose-1", 1 + offset), ("dose-2", 2 + offset)]
                        m = 2
                        labels_paths = [(label, register((label, seed), k)) for label, _ in doses]
                    elif name == "factorial-near1":
                        m = 2
                        factor = {"d": 1, "c": 1}
                        labels_paths = [(a, register((a, seed), k)) for a in ("neither", "d", "c", "both")]
                    elif not absent:
                        m = 1
                        if name == "background-full-remove":
                            actual_k = n - m
                        elif name == "background-short-add":
                            actual_k = k + m
                        treated = "high-similarity" if name.startswith("background") else "target"
                        labels_paths = [(a, register((name + "/" + a, seed), actual_k))
                                        for a in (treated, "ordinary")]
                    else:
                        labels_paths = []
                    for label, path in labels_paths:
                        arms.append(dict(name=label, path_id=path, row_count=actual_k, target_kept=int(0 in unique[path]),
                                         target_remove_fraction=0.0))
                    matches = [dict(row_delta=-1, column_delta=2, edge_delta=0, distance_delta=-2, norm_delta=-.125,
                                    cosine_gap=.25 if name.startswith("background") else None)] * m
                    trace.append(dict(selector=selector, divisor=divisor, name=name, seed=seed, arms=arms, m=m,
                                      k=k, n=n, actual_doses=doses, full_path_id="full", original_path_id=original,
                                      matches=matches, factor_rows=factor, stratum={"intervention_rows": actual_k},
                                      reason="fixture-ineligible" if absent else None))
    plan.update(unique=unique, trace=trace, starts=starts)
    items = []
    for kind, labels, truth in (("binary", ("Yes", "No"), "Yes" if visibility == "visible" else "No"),
                                ("type", ("A", "B"), "A")):
        answers = {}
        for path, keep in unique.items():
            operation, seed = tag[path]
            raw, score = ("No", -1.) if kind == "binary" else ("B", -1.)
            if kind == "binary" and operation == "original":
                raw, score = ("Yes", 1.) if visibility == "visible" else ("No.", 0.)
            if kind == "binary" and operation.startswith("defect-add/") and seed == 42 and operation.endswith("/target"):
                raw, score = "Yes", 2.
            if kind == "type":
                if operation == "full":
                    raw, score = "A", 2.
                elif operation == "defect-add/target":
                    raw, score = ("A." if seed == 44 else "A"), 2.
                elif operation == "defect-add/ordinary" and seed != 42:
                    raw, score = "A", 1.
                elif operation in {"dose-1", "dose-2", "both"}:
                    raw, score = "A", {"both": 4., "dose-1": 1., "dose-2": 2.}[operation]
                elif operation in {"d", "c"}:
                    raw, score = "B", -.5
                elif operation.startswith("background"):
                    label = operation.split("/")[-1]
                    expected = operation.startswith(("background-remove/", "background-full-remove/"))
                    raw, score = ("A", 2.) if (label == "high-similarity") == expected else ("B", -1.)
            answers[path] = _result(keep, shape, labels, raw, score)
        replay = replay_plan(plan, answers, labels, 1., .125)
        replays = {path: [deepcopy(answers[path]) for _ in range(3)] for path in replay["paths"]}
        items.append(dict(question_id=f"{view_id}-{kind}", kind=kind, labels=list(labels), truth=truth,
                          answers=answers, replays=replays))
    return dict(plan=plan, category="widget", micro=visibility == "visible" and index % 2 == 0, questions=items)


class EffectsTests(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.dir = Path(work.name)

    def test_full_threshold_equal_is_no_and_strict_and_tolerant_are_separate(self):
        items = [_item(0, status, both=False) for status in ("visible", "normal")]
        summary = analyze(iter(items), 1., .125, self.dir / "scores")
        self.assertEqual(summary["views"], 2)
        self.assertEqual(summary["pairs"], 1)
        self.assertIn("manual-pending", summary["question_gaps"])
        baseline = _load(self.dir / "scores/baseline.jsonl")
        query = dict(selector="uniform", divisor=8, kind="binary", area="all",
                     subset="available", contrast="original-vs-full")
        visible = _row(baseline, **query, visibility="visible")["first"]
        self.assertEqual(visible["arms"]["original"]["s"], 1.)
        self.assertEqual(visible["arms"]["original"]["s_minus_tau"], 0.)
        self.assertEqual(visible["arms"]["original"]["tau_equal"], 1.)
        self.assertEqual(visible["arms"]["original"]["reads"]["tau"]["alarm"], 0.)
        self.assertEqual(visible["arms"]["original"]["reads"]["zero"]["alarm"], 1.)
        normal = _row(baseline, **query, visibility="normal")["first"]
        self.assertEqual(normal["arms"]["original"]["reads"]["strict"]["valid"], 0.)
        self.assertEqual(normal["arms"]["original"]["reads"]["tolerant"]["correct"], 1.)
        self.assertEqual(normal["arms"]["original"]["zero_equal"], 1.)
        self.assertEqual(normal["arms"]["original"]["reads"]["zero"]["alarm"], 0.)

    def test_seeds_are_paired_before_averaging_and_factorial_retains_all_four_arms(self):
        analyze([_item(0, "visible", both=False)], 1., .125, self.dir / "scores")
        rows = _load(self.dir / "scores/effects.jsonl")
        match = dict(selector="uniform", divisor=8, kind="type", visibility="visible", area="all",
                     subset="available", scope=None)
        defect = _row(rows, **match, comparison="defect-add", contrast="target-vs-ordinary")["first"]
        self.assertEqual(defect["n"], 1)
        self.assertAlmostEqual(defect["transitions"]["strict"]["wrong_to_right"], 1 / 3)
        self.assertAlmostEqual(defect["transitions"]["strict"]["right_to_wrong"], 1 / 3)
        self.assertAlmostEqual(defect["effects"]["correct_strict"]["mean"], 0.)
        self.assertAlmostEqual(defect["effects"]["correct_tolerant"]["mean"], 1 / 3)
        factorial = _row(rows, **match, comparison="factorial-near1", contrast="interaction")["first"]
        self.assertEqual(factorial["effects"]["margin"]["mean"], 4.)
        self.assertEqual(set(factorial["arms"]), {"neither", "d", "c", "both"})
        self.assertEqual(factorial["effects"]["correct_strict"]["mean"], 1.)
        dose = [r for r in rows if r["comparison"] == "context-dose-near1"]
        self.assertTrue(dose and all(r["scope"] is not None for r in dose))
        self.assertTrue(all(r["scope"]["dose_offset"] == 1 and not r["scope"]["true_zero_dose"] for r in dose))
        self.assertTrue(any(r["contrast"] == "dose-2-vs-dose-1" for r in dose))

    def test_shared_scope_uses_identical_available_and_stable_view_sets(self):
        items = [_item(0, "visible"), _item(1, "visible"), _item(2, "visible", both=False)]
        exception = next(row for row in items[0]["plan"]["trace"] if
                         (row["selector"], row["divisor"], row["name"], row["seed"]) ==
                         ("uniform", 8, "defect-add", 42))
        path = next(arm["path_id"] for arm in exception["arms"] if arm["name"] == "target")
        q = items[0]["questions"][0]
        q["replays"][path][1] = _result(items[0]["plan"]["unique"][path], (4, 6), ("Yes", "No"), "No", -1.)
        missing = next(row for row in items[1]["plan"]["trace"] if
                       (row["selector"], row["divisor"], row["name"], row["seed"]) ==
                       ("visionselector", 8, "defect-add", 43))
        missed_path = next(arm["path_id"] for arm in missing["arms"] if arm["name"] == "target")
        target_question = items[1]["questions"][0]
        del target_question["answers"][missed_path]
        target_question["replays"].pop(missed_path, None)
        analyze(items, 1., .125, self.dir / "scores")
        rows = _load(self.dir / "scores/effects.jsonl")
        match = dict(divisor=8, kind="binary", visibility="visible", area="all", scope=None,
                     comparison="defect-add", contrast="target-vs-ordinary")
        available = _row(rows, **match, subset="available", selector="uniform")
        self.assertEqual((available["eligible"], available["unstable_n"], available["sensitivity_n"]), (3, 1, 2))
        shared = [_row(rows, **match, subset="common-selectors", selector=selector)
                  for selector in ("uniform", "visionselector")]
        for row in shared:
            self.assertEqual((row["eligible"], row["first"]["n"], row["stable"]["n"]), (2, 1, 0))
        with gzip.open(self.dir / "scores/replay-details.jsonl.gz", "rt") as audit:
            detail = next(row for row in map(json.loads, audit)
                          if row["view_id"] == "visible-0" and row["path_id"] == path and row["kind"] == "binary")
        self.assertEqual(detail["s"], [2., 2., -1., 2.])
        self.assertTrue({"tau-change", "zero-change"} <= set(detail["changes"]))

    def test_missing_repeat_and_varying_actual_dose_are_reported(self):
        item = _item(0, "visible", both=False, dose_varies=True)
        origin = item["plan"]["starts"][0]["path_id"]
        del item["questions"][0]["replays"][origin]
        analyze([item], 1., .125, self.dir / "scores")
        rows = _load(self.dir / "scores/baseline.jsonl")
        baseline = _row(rows, selector="uniform", divisor=3, kind="binary", area="all", subset="available")
        self.assertEqual(baseline["missing_replay_n"], 1)
        self.assertEqual(baseline["stable"]["n"], 0)
        coverage = _load(self.dir / "scores/coverage.jsonl")
        dose = _row(coverage, selector="uniform", divisor=8, area="all", comparison="context-dose-near1")
        self.assertEqual(dose["varying_seed_scope"], 1)
        self.assertEqual(dose["eligible"], 1)
        self.assertFalse(any(row["comparison"] == "context-dose-near1"
                             for row in _load(self.dir / "scores/effects.jsonl")))

    def test_background_direction_common_views_keep_actual_length_separate(self):
        analyze([_item(0, "visible", both=False)], 1., .125, self.dir / "scores")
        rows = _load(self.dir / "scores/directions.jsonl")
        direction = _row(rows, selector="uniform", divisor=8, kind="type", area="all",
                         direction_family="background-fixed-full-and-short")
        self.assertEqual(direction["scope"]["background-remove"]["treated_rows"], 3)
        self.assertEqual(direction["scope"]["background-short-add"]["treated_rows"], 4)
        self.assertEqual(direction["scope"]["background-full-remove"]["treated_rows"], 23)
        self.assertEqual(direction["first"]["expected_direction"]["margin"]["all_support"], 1)
        self.assertEqual(direction["first"]["expected_direction"]["margin"]["any_oppose"], 0)
        self.assertEqual(direction["first"]["effects"]["background-short-add"]["effect"]["margin"]["mean"], -3.)

    def test_intervals_resample_physical_objects_and_report_singleton_uncertainty(self):
        spec = pair("original", "target", "matched")
        first = View("a", "first", "p1", "widget", "C1", "visible", "tiny")
        angle = View("b", "first", "p2", "widget", "C2", "visible", "tiny")
        second = View("c", "second", "p3", "widget", "C2", "visible", "tiny")
        outcomes = []
        for view, value in ((first, -1.), (angle, -1.), (second, 2.)):
            means = np.zeros((2, 21))
            means[1, 0] = value
            outcomes.append(Outcome(view, means, np.zeros((2, 4, 4)), False, False, ()))
        result = summarize(outcomes, spec, "type")
        self.assertEqual((result["n"], result["pieces"]), (3, 2))
        self.assertEqual(result["bootstrap_draws"], 2000)
        self.assertEqual(result["effects"]["margin"]["mean"], 0.)
        self.assertEqual(result["effects"]["margin"]["ci95"], [-1., 2.])
        self.assertIsNone(summarize(outcomes[:2], spec, "type")["effects"]["margin"]["ci95"])

    def test_rejects_duplicate_views_and_changed_replay_identity_atomically(self):
        good = _item(0, "visible", both=False)
        output = self.dir / "scores"
        with self.assertRaisesRegex(ValueError, "Duplicate view"):
            analyze([good, good], 1., .125, output)
        self.assertFalse(output.exists())
        wrong = deepcopy(good)
        replays = wrong["questions"][0]["replays"]
        replays[next(iter(replays))][0]["input_hash"] = "wrong prompt"
        with self.assertRaisesRegex(ValueError, "replay changed"):
            analyze([wrong], 1., .125, output)
        self.assertFalse(output.exists())

    def test_host_strict_parser_rejects_overlength_and_tolerant_only_allows_one_period(self):
        labels = ("A", "B")
        self.assertIsNone(parsed(dict(raw_response="A", nt=9), labels))
        self.assertIsNone(parsed(dict(raw_response="A..", nt=2), labels, tolerant=True))
        self.assertEqual(parsed(dict(raw_response="  A.  ", nt=2), labels, tolerant=True), "A")
        self.assertIsNone(parsed(dict(raw_response="a ", nt=2), labels, tolerant=True))

    def test_synthetic_operator_plan_round_trips_through_analysis(self):
        fixture = test_editplan.EditPlanTests
        fixture.setUpClass()
        self.addCleanup(fixture.doClassCleanups)
        summary = []
        for image, mate, truth in ((fixture.visible, fixture.normal, "Yes"), (fixture.normal, fixture.visible, "No")):
            with patch.object(editplan, "DESIGN_SHA256", fixture.lock):
                plan = editplan.build(fixture.root, image, mate, fixture.features, fixture.uniform)
            plan = json.loads(json.dumps(plan))
            labels = ("Yes", "No")
            answers = {path: _result(keep, (24, 24), labels, truth, 2.0 if truth == "Yes" else -1.0)
                       for path, keep in plan["unique"].items()}
            replay = replay_plan(plan, answers, labels, 1., .125)
            replays = {path: [deepcopy(answers[path]) for _ in range(3)] for path in replay["paths"]}
            summary.append(dict(plan=plan, category="part", micro=truth == "Yes",
                                questions=[dict(question_id=image["view_id"] + "-binary", kind="binary", labels=labels,
                                                truth=truth, answers=answers, replays=replays)]))
        result = analyze(iter(summary), 1., .125, self.dir / "scores")
        self.assertEqual(result["pairs"], 1)
        self.assertEqual(result["questions"], 2)
        self.assertIn("replay-details.jsonl.gz", result["files"])
        self.assertTrue(_load(self.dir / "scores/matching.jsonl"))


if __name__ == "__main__":
    unittest.main()
