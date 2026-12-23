"""Same-view automatic correctness uses matched paths, seeds and frozen denominators."""

from copy import deepcopy
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from ivt.spec import put, sha

from diagnostics.auto_joint import JointAnalysis, _launch, _parser
from diagnostics.operators import SEEDS
from diagnostics.panel import replay_plan

from test_effects import _item, _result, _row


def _question(item, kind):
    return next(question for question in item["questions"] if question["kind"] == kind)


def _refresh(item, question):
    labels = tuple(question["labels"])
    answers = question["answers"]
    planned = replay_plan(item["plan"], answers, labels, 1., .125)
    question["replays"] = {path: [deepcopy(answers[path]) for _ in range(3)] for path in planned["paths"]}


def _joint_item(index, visibility, *, location=True, both=False, varying_dose=False):
    item = _item(index, visibility, both=both, dose_varies=varying_dose)
    if location:
        question = deepcopy(_question(item, "type"))
        question.update(kind="location", question_id=item["plan"]["view_id"] + "-location")
        item["questions"].append(question)
    return item


def _answers(item, kind, values):
    question = _question(item, kind)
    for path, raw in values.items():
        selected = item["plan"]["unique"][path]
        shape = item["plan"]["case"]["grid"]["shape"]
        question["answers"][path] = _result(selected, shape, tuple(question["labels"]), raw, 1.)
    _refresh(item, question)


def _arm(item, comparison, name, seed=42, divisor=3):
    row = next(row for row in item["plan"]["trace"] if row["selector"] == "uniform"
               and row["name"] == comparison and row["seed"] == seed and row["divisor"] == divisor)
    return next(arm["path_id"] for arm in row["arms"] if arm["name"] == name)


def _summarize(items):
    effects, coverage = [], []
    analysis = JointAnalysis(1., .125, {"effects": effects.append, "coverage": coverage.append})
    for item in items:
        analysis.add(item)
    return analysis.finish(), effects, coverage


class AutoJointTests(TestCase):
    def test_missing_location_and_strict_failure_with_visible_and_normal_split(self):
        items = [_joint_item(index, visibility, location=index == 0 or visibility == "normal")
                 for index in (0, 1) for visibility in ("normal", "visible")]
        visible = items[1]
        original = _arm(visible, "full-vs-original", "original")
        _answers(visible, "type", {"full": "A", original: "A"})
        _answers(visible, "location", {"full": "A", original: "A."})
        summary, effects, coverage = _summarize(items)
        self.assertEqual(summary["visibility_counts"], {"normal": 2, "visible": 2})
        query = dict(selector="uniform", divisor=3, comparison="full-vs-original", area="all")
        visible_coverage = _row(coverage, **query, visibility="visible")
        self.assertEqual((visible_coverage["views"], visible_coverage["frozen_views"],
                          visible_coverage["missing_location"], visible_coverage["both_questions"]), (2, 4, 1, 1))
        visible_result = _row(effects, **query, visibility="visible", subset="available")
        self.assertEqual(visible_result["first"]["n"], 1)
        self.assertEqual(visible_result["first"]["arms"]["original"],
                         dict(both_correct=0, both_wrong=0, type_only=1, location_only=0, only_one_correct=1))
        self.assertEqual(visible_result["first"]["transitions"]["right_to_wrong"], 1)
        self.assertEqual(visible_result["first"]["both_correct_effect"]["mean"], -1)
        self.assertIsNone(visible_result["first"]["both_correct_effect"]["ci95"])
        self.assertEqual(_row(effects, **query, visibility="normal", subset="available")["first"]["n"], 2)
        self.assertEqual(_row(effects, **query, visibility="normal", subset="matched-visible-normal")["first"]["n"], 1)

    def test_joint_pairing_uses_same_seed_and_intervals_cluster_objects(self):
        items = [_joint_item(index, "visible") for index in (0, 1)]
        for item in items:
            target = [_arm(item, "defect-add", "target", seed) for seed in SEEDS]
            ordinary = [_arm(item, "defect-add", "ordinary", seed) for seed in SEEDS]
            _answers(item, "type", dict(zip(target + ordinary, ["A", "B", "A", "B", "A", "B"], strict=True)))
            _answers(item, "location", dict(zip(target + ordinary, ["B", "A", "A", "B", "A", "B"], strict=True)))
        _, effects, _ = _summarize(items)
        row = _row(effects, selector="uniform", divisor=3, comparison="defect-add", area="all",
                   visibility="visible", subset="available", scope=None, contrast_role="matched")
        first = row["first"]
        self.assertEqual((first["n"], first["pieces"], first["bootstrap_draws"]), (2, 2, 2000))
        self.assertEqual(first["arms"]["target"]["both_correct"], 1 / 3)
        self.assertEqual(first["arms"]["target"]["only_one_correct"], 2 / 3)
        self.assertEqual(first["transitions"]["wrong_to_right"], 2 / 3)
        self.assertEqual(first["transitions"]["right_to_wrong"], 2 / 3)
        self.assertEqual(first["both_correct_effect"]["ci95"], [0., 0.])
        self.assertIsNone(row["stable"])

    def test_replay_instability_in_either_question_does_not_rewrite_initial(self):
        items = [_joint_item(index, "visible") for index in (0, 1)]
        question = _question(items[0], "location")
        question["replays"]["full"][0]["raw_response"] = "B"
        _, effects, _ = _summarize(items)
        row = _row(effects, selector="uniform", divisor=8, comparison="full-vs-original", area="all",
                   visibility="visible", subset="available")
        self.assertEqual((row["first"]["n"], row["unstable_n"], row["sensitivity_n"], row["stable"]["n"]),
                         (2, 1, 1, 1))
        self.assertEqual(row["changes"]["location/strict-change"], 1)
        self.assertEqual(row["first"]["arms"]["full"]["both_correct"], 1.)

    def test_missing_location_initial_and_missing_replay_have_different_denominators(self):
        items = [_joint_item(index, "visible") for index in (0, 1)]
        initial_gap = _question(items[0], "location")
        initial_gap["answers"].pop("full")
        initial_gap["replays"].pop("full")
        _question(items[1], "location")["replays"].pop("full")
        _, effects, _ = _summarize(items)
        row = _row(effects, selector="uniform", divisor=8, comparison="full-vs-original", area="all",
                   visibility="visible", subset="available")
        self.assertEqual((row["eligible"], row["first"]["n"], row["missing_initial"]), (2, 1, 1))
        self.assertEqual((row["missing_replay_n"], row["sensitivity_n"], row["stable"]["n"]), (1, 0, 0))

    def test_factorial_four_arms_common_selectors_and_unpooled_exact_scopes(self):
        items = [_joint_item(0, "visible", both=True), _joint_item(1, "visible", both=True, varying_dose=True)]
        _, effects, coverage = _summarize(items)
        query = dict(selector="uniform", divisor=3, visibility="visible", area="all")
        row = _row(effects, **query, comparison="factorial-near1", subset="common-selectors", scope=None,
                   contrast_role="interaction")
        self.assertEqual(row["first"]["n"], 2)
        self.assertEqual(set(row["first"]["arms"]), {"neither", "d", "c", "both"})
        self.assertEqual(row["first"]["both_correct_effect"]["mean"], 1.)
        self.assertNotIn("transitions", row["first"])
        dose = _row(coverage, **query, comparison="context-dose-near1")
        self.assertEqual((dose["joint_edit_eligible"], dose["varying_seed_exact_scope"], dose["joint_scope_eligible"]),
                         (2, 1, 1))
        for row in effects:
            if row["comparison"] in {"context-dose-near1", "background-short-add", "background-full-remove"}:
                self.assertIsNotNone(row["scope"])
                self.assertNotIn("by_seed", row["scope"])
                if row["comparison"] == "context-dose-near1":
                    self.assertEqual(row["first"]["n"], 1)
                    self.assertEqual(row["scope"]["dose_m"], 2)
                    self.assertFalse(row["scope"]["true_zero_dose"])

    def test_background_lengths_varying_within_a_view_stay_in_coverage(self):
        item = _joint_item(0, "visible")
        plan = item["plan"]
        row = next(row for row in plan["trace"] if row["name"] == "background-full-remove"
                   and row["divisor"] == 8 and row["seed"] == 44)
        row.update(m=2, stratum={"intervention_rows": 22})
        for offset, arm in enumerate(row["arms"]):
            path = f"shorter-{offset}"
            arm.update(path_id=path, row_count=22)
            plan["unique"][path] = list(range(offset, 22 + offset))
        for question in item["questions"]:
            _answers(item, question["kind"], {"shorter-0": question["truth"], "shorter-1": question["truth"]})
        _, effects, coverage = _summarize([item])
        query = dict(selector="uniform", divisor=8, comparison="background-full-remove", area="all",
                     visibility="visible")
        row = _row(coverage, **query)
        self.assertEqual((row["joint_edit_eligible"], row["varying_seed_exact_scope"], row["joint_scope_eligible"]),
                         (1, 1, 0))
        self.assertFalse(any(all(effect[key] == value for key, value in query.items()) for effect in effects))

    def test_joint_requires_same_visual_tensor(self):
        item = _joint_item(0, "visible")
        _question(item, "location")["answers"]["full"]["visual_hash"] = "different-tensor"
        with self.assertRaisesRegex(ValueError, "different original visual tensors"):
            _summarize([item])

    def test_cli_checks_source_digest_and_keeps_review_quick_sealed(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs = root / "jobs"
            runs.write_text("job\n")
            evidence = root / "evidence.json"
            put(evidence, {"analysis": "effects"})
            args = ["--runs", str(runs), "--output", str(root / "out"), "--scope", "quick",
                    "--selectors", "uniform", "--calibration-sha256", "a" * 64]
            with patch("diagnostics.receipts.reviewed_panel") as open_panel:
                with self.assertRaisesRegex(ValueError, "source Effects evidence SHA-256 changed"):
                    _launch(_parser().parse_args(args + ["--e001-runs", str(runs), "--receipts-evidence", str(evidence),
                                                         "--receipts-evidence-sha256", "b" * 64]))
                with self.assertRaisesRegex(ValueError, "different scope"):
                    _launch(_parser().parse_args(args + ["--e001-runs", str(runs), "--receipts-evidence", str(evidence),
                                                         "--receipts-evidence-sha256", sha(evidence)]))
                with self.assertRaisesRegex(ValueError, "sealed review requires a prelock and full scope"):
                    _launch(_parser().parse_args(args + ["--panel-sha256", "c" * 64, "--prelock-sha256", "d" * 64]))
                open_panel.assert_not_called()
            self.assertFalse((root / "out").exists())

    def test_no_joint_rows_for_views_without_both_questions(self):
        item = _joint_item(0, "normal", location=False)
        _, effects, coverage = _summarize([item])
        self.assertEqual(effects, [])
        self.assertTrue(coverage)
        self.assertTrue(all(row["missing_location"] == 1 and row["joint_edit_eligible"] == 0 for row in coverage))
        self.assertNotIn(item["plan"]["view_id"], json.dumps(coverage))

    def test_synthetic_review_uses_exact_locked_entrypoint_and_no_e001_reads(self):
        item = _joint_item(0, "visible")
        name = item["plan"]["view_id"]
        panel_sha, prelock_sha, calibration_sha = "b" * 64, "c" * 64, "d" * 64
        item["plan"]["case"]["split"] = "sealed-review"
        item["plan"]["cohort_sha256"] = panel_sha
        panel = SimpleNamespace(sealed=True, sha=panel_sha, selected=lambda *_: [name])

        def verified_rows(jobs, cohort, selectors, threshold, band, calibration, final, reference,
                          ledger, evidence, names):
            self.assertEqual((jobs, cohort, selectors, reference, names), (["job"], panel, ("uniform",), None, [name]))
            evidence.append(dict(run_id="job", launcher_sha256="e" * 64, protocol="f" * 64, summary="0" * 64))
            yield item

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs, out, fake_panel = root / "jobs", root / "out", root / "frozen-panel"
            runs.write_text("job\n")
            args = _parser().parse_args(["--runs", str(runs), "--output", str(out), "--scope", "all",
                                        "--selectors", "uniform", "--calibration-sha256", calibration_sha,
                                        "--panel", str(fake_panel), "--panel-sha256", panel_sha,
                                        "--prelock-sha256", prelock_sha])
            with (patch("diagnostics.receipts.reviewed_panel", return_value=(panel, 1., .125)) as open_panel,
                  patch("diagnostics.receipts.originals") as originals,
                  patch("diagnostics.receipts.collect", side_effect=verified_rows)):
                evidence_sha = _launch(args)
                open_panel.assert_called_once_with(fake_panel, panel_sha, ("uniform",), None,
                                                   calibration_sha, prelock_sha)
                originals.assert_not_called()
            evidence, summary = (json.loads((out / name).read_text()) for name in ("evidence.json", "summary.json"))
            self.assertEqual((evidence["prelock"], evidence_sha, summary["split"]),
                             (prelock_sha, sha(out / "evidence.json"), "sealed-review"))
            self.assertEqual(evidence["summary_sha256"], sha(out / "summary.json"))
            with gzip.open(out / "contrasts.jsonl.gz", "rt") as contrasts:
                self.assertNotIn(name, contrasts.read())
