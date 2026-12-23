"""CPU-only S0 readout checks with synthesized features, splits, and labels."""
from dataclasses import replace
import hashlib
import itertools
from pathlib import Path
import unittest

import torch

from s0.geometry import Grid, MERGE, WIDTH
from s0.head import image_scores, rank_rows, select_rows
from s0.manifest import DATASET_REVISION, Manifest, View
from s0.readouts import (
    DirectScores, HostSelection, ProbeLabel, ProbePlan, ReadoutRun, SelectionArm, ViewKey,
    calibrate, calibration_sha256, direct_cohort_sha256, direct_scores, evaluate_direct, fit_probe, host_tensor_sha256,
    label_cohort_sha256, predict_probe, probe_sha256, visual_cohort_sha256, visual_readout,
)
from s0.records import FIXTURE, Sources


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def fixture_view(view_id, role, visibility="normal", *, object_id=None):
    return View(
        view_id=view_id, object_id=object_id or f"object-{view_id}",
        category="hold" if role == "held-out" else "train-cat", role=role,
        source_sha256=digest(view_id), visibility=visibility, visibility_evidence="fixture",
        mask_sha256=digest(f"mask-{view_id}") if visibility == "visible" else None,
    )


class ReadoutTests(unittest.TestCase):
    def setUp(self):
        self.run = ReadoutRun(digest("manifest"), digest("host"), digest("head"), Grid(3, 3))
        self.arm = SelectionArm(self.run, 3)
        self.calibration = tuple(fixture_view(f"cal-{i}", "calibration") for i in range(20))
        self.cal_other = fixture_view("cal-other", "calibration")
        self.cal_bad = fixture_view("cal-invisible", "calibration", "invisible")
        self.train = (
            fixture_view("tr0", "train", "visible"),
            fixture_view("tr1", "train"),
            fixture_view("tr2", "train"),
        )
        self.design = (
            fixture_view("d0", "design", "visible"),
            fixture_view("d1", "design", "normal", object_id="shared"),
            fixture_view("d2", "design", "invisible"),
            fixture_view("d3", "design", "visible"),
            fixture_view("d4", "design", "normal", object_id="shared"),
        )
        self.excluded = fixture_view("unknown", "design", "excluded")
        self.confirm = fixture_view("sealed", "confirmation")
        self.held = fixture_view("held", "held-out")
        self.views = (*self.calibration, self.cal_other, self.cal_bad, *self.train, *self.design,
                      self.excluded, self.confirm, self.held)
        self.sources = self.make_sources(self.views)

    def make_sources(self, views):
        manifest = Manifest(views, dataset_revision=DATASET_REVISION,
                            training_categories=("train-cat",), held_out=("hold",))
        return Sources(manifest, {}, Path("."), self.run.source_sha256, FIXTURE)

    @staticmethod
    def ids(views):
        return tuple(view.view_id for view in views)

    def make_scores(self, views, pairs):
        return tuple(DirectScores(ViewKey.of(view), self.run, maximum, top)
                     for view, (maximum, top) in zip(views, pairs, strict=True))

    def lock(self):
        rows = self.make_scores(self.calibration, [(i, i // 2) for i in range(20)])
        return calibrate(self.sources, self.run, self.ids(self.calibration), rows)

    def evaluate(self, ids, rows, lock, **kwargs):
        frozen = dict(
            calibration_ids=self.ids(self.calibration), expected_calibration_sha256=calibration_sha256(self.lock()),
            expected_design_sha256=direct_cohort_sha256(rows),
        )
        return evaluate_direct(self.sources, self.run, ids, rows, lock, **(frozen | kwargs))

    def test_direct_top_ceiling_and_bf16_resolution(self):
        run = replace(self.run, grid=Grid(1, 101))
        logits = torch.arange(101, dtype=torch.float32)
        result = direct_scores(self.sources, run, self.design[0], logits)
        self.assertEqual((result.max, result.top_one_percent), (100, 99.5))
        logits = torch.zeros(101, dtype=torch.bfloat16)
        logits[:2] = torch.tensor([1 + 2 ** -7, 1])
        high = direct_scores(self.sources, run, self.design[0], logits)
        logits[:2] = 1
        low = direct_scores(self.sources, run, self.design[1], logits)
        self.assertEqual(high.top_one_percent, 1 + 2 ** -8)
        self.assertEqual(low.top_one_percent, 1)
        one_grid = replace(run, grid=Grid(1, 1))
        one = direct_scores(self.sources, one_grid, self.calibration[0], torch.tensor([-3.]))
        self.assertEqual((one.max, one.top_one_percent), (-3, -3))
        with self.assertRaises(ValueError):
            direct_scores(self.sources, one_grid, self.design[0], torch.tensor([float("nan")]))
        with self.assertRaises(ValueError):
            DirectScores(ViewKey.of(self.design[0]), run, -1, 2)

    def test_host_and_detector_keep_same_sub_ulp_mean(self):
        run = replace(self.run, grid=Grid(24, 24))
        for dtype in (torch.bfloat16, torch.float32):
            logits = torch.ones(run.grid.n, dtype=dtype)
            logits[0] += torch.finfo(dtype).eps
            maximum, top = image_scores(logits)
            row = direct_scores(self.sources, run, self.design[0], logits)
            self.assertEqual((float(maximum), float(top)), (row.max, row.top_one_percent))
            self.assertEqual(row.top_one_percent, (6 + torch.finfo(dtype).eps) / 6)

    def test_independent_calibration_detections_and_ranking_ties(self):
        cut = self.lock()
        self.assertEqual((cut.max.value, cut.max.equal, cut.max.above), (18, 1, 1))
        self.assertEqual((cut.top_one_percent.value, cut.top_one_percent.equal,
                          cut.top_one_percent.above), (9, 2, 0))
        rows = self.make_scores(self.design, [(20, 10), (20, 9), (18, 9), (17, 11), (21, 9)])
        report = self.evaluate(self.ids(self.design), rows, cut)
        maximum, top = report.max, report.top_one_percent
        self.assertEqual((maximum.tp, maximum.fp, maximum.tn, maximum.fn), (1, 2, 1, 1))
        self.assertEqual((top.tp, top.fp, top.tn, top.fn), (2, 0, 3, 0))
        self.assertEqual((maximum.normal_n, maximum.normal_fp, maximum.invisible_n,
                          maximum.invisible_fp), (2, 2, 1, 0))
        self.assertEqual((maximum.n_objects, maximum.n_groups), (4, 4))
        self.assertFalse(maximum.alarms[2].predicted)
        self.assertTrue(maximum.alarms[2].equal)
        self.assertEqual(maximum.alarms[2].visibility, "invisible")
        self.assertAlmostEqual(maximum.auroc, 1.5 / 6)
        self.assertAlmostEqual(maximum.ap, (1 / 3 + 2 / 5) / 2)
        self.assertEqual((top.ap, top.auroc, top.fpr, top.recall), (1, 1, 0, 1))
        for order in itertools.islice(itertools.permutations(range(len(rows))), 12):
            permuted = self.evaluate(tuple(self.design[i].view_id for i in order),
                                     [rows[i] for i in order], cut)
            self.assertEqual((permuted.max.ap, permuted.max.auroc), (maximum.ap, maximum.auroc))

    def test_undefined_denominators(self):
        for view, expected in ((self.design[0], (1, None, 1, None)),
                               (self.design[1], (None, None, None, 0))):
            row = self.make_scores((view,), [(19 if view.visibility == "visible" else 18, 9)])
            report = self.evaluate((view.view_id,), row, self.lock()).max
            self.assertEqual((report.ap, report.auroc, report.recall, report.fpr), expected)

    def test_calibration_registered_ids_scores_and_recipe(self):
        cut = self.lock()
        ids = self.ids(self.design[:1])
        design = self.make_scores(self.design[:1], [(19, 10)])
        other = self.make_scores((self.cal_other,), [(30, 29)])
        changed_ids = (*self.ids(self.calibration[:-1]), self.cal_other.view_id)
        wrong = calibrate(self.sources, self.run, changed_ids, (*cut.rows[:-1], *other))
        with self.assertRaises(ValueError):
            self.evaluate(ids, design, wrong, expected_calibration_sha256=calibration_sha256(wrong))
        shifted = tuple(replace(row, max=row.max + 3) for row in cut.rows)
        wrong = calibrate(self.sources, self.run, self.ids(self.calibration), shifted)
        with self.assertRaises(ValueError):
            self.evaluate(ids, design, wrong)
        tampered_design = [replace(design[0], max=50)]
        with self.assertRaises(ValueError):
            self.evaluate(ids, tampered_design, cut, expected_design_sha256=direct_cohort_sha256(design))
        changed_threshold = replace(cut, max=replace(cut.max, value=17))
        with self.assertRaises(ValueError):
            self.evaluate(ids, design, changed_threshold)
        for field in ("checkpoint_sha256", "host_sha256", "source_sha256"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.evaluate(ids, [replace(design[0], run=replace(self.run, **{field: digest("other")}))], cut)

    def test_cohort_identity_and_split_guards(self):
        cut = self.lock()
        rows = self.make_scores(self.design[:2], [(19, 10), (18, 8)])
        ids = self.ids(self.design[:2])
        for wrong in (rows[:1], rows[::-1], (rows[0], rows[0]),
                      (replace(rows[0], key=replace(rows[0].key, object_id="another")), rows[1])):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                self.evaluate(ids, wrong, cut)
        changed = replace(self.design[0], visibility="normal", mask_sha256=None)
        changed_source = self.make_sources(changed if view == self.design[0] else view for view in self.views)
        with self.assertRaises(ValueError):
            evaluate_direct(changed_source, self.run, ids, rows, cut, calibration_ids=self.ids(self.calibration),
                            expected_calibration_sha256=calibration_sha256(cut),
                            expected_design_sha256=direct_cohort_sha256(rows))
        for view in (self.cal_bad, self.design[1], self.confirm, self.held):
            scores = self.make_scores((view,), [(19, 10)])
            with self.subTest(view=view), self.assertRaises(ValueError):
                calibrate(self.sources, self.run, (view.view_id,), scores)
        for view in (self.calibration[0], self.train[0], self.confirm, self.held, self.excluded):
            scores = self.make_scores((view,), [(19, 10)])
            with self.subTest(view=view), self.assertRaises(ValueError):
                self.evaluate((view.view_id,), scores, cut)

    def visual_input(self, view, value, *, arm=None):
        arm = arm or self.arm
        grid = arm.run.grid
        rows = torch.zeros(grid.n, WIDTH, dtype=torch.bfloat16)
        logits = torch.tensor([0., 5., 0., 5., 0., 0., 0., 0., 1.])
        keep = select_rows(rank_rows(logits), arm.k)
        rows[keep, 0] = value
        rows[0, 0] = 999.
        result = dict(
            view_id=view.view_id, divisor=arm.divisor, reference_n=0, n=grid.n, k=arm.k,
            grid=[[1, grid.h * MERGE, grid.w * MERGE]], selected=keep.tolist(),
            selected_sha=host_tensor_sha256(keep), visual_hash=host_tensor_sha256(rows),
            direct_scores=dict(quadrant="top-right"),
        )
        return rows, logits, result

    def make_feature(self, view, value, *, arm=None):
        arm = arm or self.arm
        rows, logits, host_result = self.visual_input(view, value, arm=arm)
        if view.role == "train":
            expected = HostSelection(
                ViewKey.of(view), arm, host_result["visual_hash"], tuple(host_result["selected"]),
            )
        else:
            expected = HostSelection.from_result(view, arm, host_result)
        return visual_readout(self.sources, expected, rows, logits)

    def test_visual_control_verifies_host_artifact_and_exact_rank(self):
        view = self.design[0]
        rows, logits, result = self.visual_input(view, 4.)
        expected = HostSelection.from_result(view, self.arm, result)
        visual = visual_readout(self.sources, expected, rows, logits)
        self.assertEqual(visual.host.selected, (1, 3, 8))
        self.assertEqual(visual.quadrant, "top-right")
        self.assertEqual(float(visual.mean[0]), 4)
        for malformed in (
            dict(view_id="other"), dict(divisor=8), dict(k=1), dict(reference_n=1),
            dict(grid=[[1, 9, 4]]), dict(selected_sha=digest("other")), dict(selected=[]),
            dict(selected=[8, 3, 1]), dict(selected=[1, 1, 8]), dict(selected=[-1, 3, 9]),
        ):
            with self.subTest(malformed=malformed), self.assertRaises(ValueError):
                HostSelection.from_result(view, self.arm, result | malformed)
        changed = [0, 1, 8]
        other = HostSelection.from_result(view, self.arm,
                                          result | dict(selected=changed, selected_sha=host_tensor_sha256(torch.tensor(changed))))
        with self.assertRaises(ValueError):
            visual_readout(self.sources, other, rows, logits)
        with self.assertRaises(ValueError):
            visual_readout(self.sources, expected, rows * 2, logits)
        same_bytes = rows.view(torch.float16)
        self.assertEqual(host_tensor_sha256(rows), host_tensor_sha256(same_bytes))
        with self.assertRaises(ValueError):
            visual_readout(self.sources, expected, same_bytes, logits)
        changed_scores = logits.clone()
        changed_scores[3] += 1
        with self.assertRaises(ValueError):
            visual_readout(self.sources, expected, rows, changed_scores)
        with self.assertRaises(ValueError):
            self.make_feature(self.held, 1.)
        with self.assertRaises(ValueError):
            self.make_feature(self.confirm, 1.)

    def probe_inputs(self, *, scale=2.):
        train = tuple(self.make_feature(view, value) for view, value in zip(self.train, (-scale, scale, 0.)))
        gold = tuple(
            ProbeLabel(row.key, label, digest(row.key.view_id + " annotation") if label is not None else None)
            for row, label in zip(train, ("a", "b", None))
        )
        design = (self.make_feature(self.design[0], -scale), self.make_feature(self.design[1], scale))
        plan = ProbePlan(self.arm, "slot-position", ("b", "a"), self.ids(self.train),
                         visual_cohort_sha256(train), label_cohort_sha256("slot-position", gold))
        return plan, train, gold, design

    def predict(self, plan, selection, probe, **kwargs):
        frozen = dict(expected_probe_sha256=probe_sha256(probe),
                      expected_readouts_sha256=visual_cohort_sha256(selection))
        return predict_probe(self.sources, plan, self.ids(self.design[:2]), selection, probe, **(frozen | kwargs))

    def test_probe_predictions_missing_labels_and_ill_conditioning(self):
        for scale in (2., 1e8):
            plan, train, gold, design = self.probe_inputs(scale=scale)
            probe = fit_probe(self.sources, plan, train, gold)
            self.assertEqual((probe.label_counts, probe.unlabelled), ((1, 1), 1))
            self.assertEqual(probe.labelled_keys, tuple(row.key for row in gold[:2]))
            predictions = self.predict(plan, design, probe)
            self.assertEqual([row.label for row in predictions], ["a", "b"])
            self.assertEqual([row.key for row in predictions], [row.key for row in design])
        missing_plan = replace(plan, vocabulary=("a", "b", "c"))
        missing = fit_probe(self.sources, missing_plan, train, gold)
        self.assertIsNone(missing.weights)
        self.assertEqual(missing.label_counts, (1, 1, 0))
        self.assertTrue(all(row.scores is None and row.label is None
                            for row in self.predict(missing_plan, design, missing)))

    def test_design_requires_registered_host_quadrant_but_training_does_not(self):
        view = self.design[0]
        rows, logits, result = self.visual_input(view, 4.)
        expected = HostSelection.from_result(view, self.arm, result)
        with self.assertRaises(ValueError):
            visual_readout(self.sources, replace(expected, quadrant=None), rows, logits)
        self.assertIsNone(self.make_feature(self.train[0], 2.).host.quadrant)

        plan, train, gold, design = self.probe_inputs()
        probe = fit_probe(self.sources, plan, train, gold)
        missing = replace(design[0], host=replace(design[0].host, quadrant=None))
        with self.assertRaises(ValueError):
            self.predict(plan, (missing, design[1]), probe)

    def test_probe_registration_rejects_mixed_budgets_relabelling_and_tampering(self):
        plan, train, gold, design = self.probe_inputs()
        probe = fit_probe(self.sources, plan, train, gold)
        for wrong in (gold[::-1], (replace(gold[0], label="b"), *gold[1:]),
                      (replace(gold[0], annotation_sha256=digest("other")), *gold[1:])):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                fit_probe(self.sources, plan, train, wrong)
        with self.assertRaises(ValueError):
            fit_probe(self.sources, replace(plan, target="different"), train, gold)
        wrong_arm = self.make_feature(self.train[0], -2., arm=SelectionArm(self.run, 8))
        wrong_train = (wrong_arm, *train[1:])
        with self.assertRaises(ValueError):
            fit_probe(self.sources, replace(plan, training_readouts_sha256=visual_cohort_sha256(wrong_train)),
                      wrong_train, gold)
        expected_readouts = visual_cohort_sha256(design)
        good_probe = probe_sha256(probe)
        bogus_row = replace(design[0], host=replace(design[0].host, selected=(0, 1, 8)))
        for wrong in ((bogus_row, design[1]), (replace(design[0], mean=design[0].mean + 1), design[1]),
                      (replace(design[0], quadrant="top-left"), design[1]), design[::-1]):
            with self.subTest(case=type(wrong[0])), self.assertRaises(ValueError):
                self.predict(plan, wrong, probe, expected_readouts_sha256=expected_readouts)
        for wrong_probe in (replace(probe, weights=probe.weights + 1),
                            replace(probe, labelled_keys=()),
                            replace(probe, weights=None, intercept=None)):
            with self.assertRaises(ValueError):
                predict_probe(self.sources, plan, self.ids(self.design[:2]), design, wrong_probe,
                              expected_probe_sha256=good_probe, expected_readouts_sha256=expected_readouts)
        with self.assertRaises(ValueError):
            self.predict(replace(plan, target="different"), design, probe)
        changed = replace(self.train[0], object_id="different")
        other_source = self.make_sources(changed if view == self.train[0] else view for view in self.views)
        with self.assertRaises(ValueError):
            predict_probe(other_source, plan, self.ids(self.design[:2]), design, probe,
                          expected_probe_sha256=good_probe, expected_readouts_sha256=expected_readouts)
