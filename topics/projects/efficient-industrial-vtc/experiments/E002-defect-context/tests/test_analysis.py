"""Numeric unit fixtures for scoring formulas. No input is a model prediction."""
from dataclasses import replace
import hashlib
import unittest

import numpy as np
from PIL import Image

from diagnostics.analysis import (CalibrationView, Paired, Question, cluster_interval,
                                  inventory, repeat_band, score, threshold)
from diagnostics.geometry import defect_regions, normal_regions
from diagnostics.host_records import HostRecord, freeze_request
from diagnostics.operators import SEEDS, budget
from test_operators import fixture, make_editor, without_defect


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.case, self.mask, self.features, self.original, self.regions = fixture()
        self.editor = make_editor(self.regions, self.original, self.features)
        self.qd = Question("d", self.case, "type", ("A", "B"), (3, 4), "A", self.request(self.case, "d"))
        self.qs = Question("structure", self.case, "structure", ("A", "B"), (3, 4), "B",
                           self.request(self.case, "structure"))
        self.qb = Question("b", self.case, "binary", ("Yes", "No"), (9454, 2753), "Yes",
                           self.request(self.case, "b"))
        self.baselines = {seed: self.pick(self.editor, seed, "full-vs-original") for seed in SEEDS}

    @staticmethod
    def request(case, qid):
        color = tuple(hashlib.sha256(case.image.encode()).digest()[:3])
        image = Image.new("RGB", case.grid.source_hw[::-1], color)
        return freeze_request(case.image, qid, image, f"fixture prompt {qid}")

    def question_as(self, question, **changes):
        case, qid = changes.get("case", question.case), changes.get("id", question.id)
        return replace(question, **changes, request=self.request(case, qid))

    @staticmethod
    def record(request, arm, raw):
        hashes = {"input_hash": request.prompt_sha256, "visual_hash": request.rgb_sha256,
                  "pre_position_hash": "a" * 64}
        return HostRecord._capture(request, arm, raw | hashes)

    @staticmethod
    def pick(editor, seed, name):
        return next(row for row in editor.comparisons(seed) if row.name == name)

    @staticmethod
    def raw(case, selected, options, response, logits, nt=1):
        n = case.grid.n
        h, w = case.grid.shape
        result = dict(n=n, k=n if selected is None else len(selected), selected=selected,
                      grid=[[1, 2 * h, 2 * w]], reference_n=0,
                      raw_response=response, generated_ids=[7] * nt, stop="eos",
                      nt=nt, option_ids=options, option_logits=logits)
        if options == (9454, 2753):
            result.update(yes=-1.0 + logits[0], no=-1.0 + logits[1], s=logits[0] - logits[1])
        return result

    def row(self, q, response, logits, *, arm="original", seed=42, comparison=None, threshold_value=None, nt=1):
        comparison = self.baselines[seed] if comparison is None else comparison
        raw = self.raw(q.case, comparison.selected(arm), q.option_ids, response, logits, nt)
        return score(q, self.record(q.request, arm, raw), threshold=threshold_value, comparison=comparison, arm=arm)

    def cal(self, i, scores, **changes):
        case = replace(self.case, **({"image": f"cal-view-{i}", "piece": f"cal-piece-{i}",
                                     "split": "calibration", "visibility": "normal"} | changes))
        request = self.request(case, "calibration-binary")
        records = tuple(self.record(request, "full", self.raw(case, None, (9454, 2753), "", (s, 0.)))
                        for s in scores)
        return CalibrationView(case, request, records)

    def test_validity_and_margin(self):
        yes = self.row(self.qb, " YES\n", (0.25, 0.0), threshold_value=0.25).reading
        self.assertTrue(yes.correct)
        self.assertEqual(yes.margin, 0.25)
        self.assertFalse(yes.alarm)
        self.assertTrue(yes.trace()["threshold_equal"])
        self.assertTrue(yes.zero_alarm)
        lower = self.row(self.qd, "a", (2.0, -2.0)).reading
        self.assertFalse(lower.correct)
        self.assertIsNone(lower.parsed)
        self.assertEqual(lower.margin, 4.0)
        late = self.row(self.qd, "A", (2.0, -2.0), nt=9).reading
        self.assertFalse(late.correct)
        with self.assertRaises(ValueError):
            self.row(self.qb, "Yes", (0.0, 0.0))
        with self.assertRaises(ValueError):
            replace(self.qb, truth="No")
        with self.assertRaises(ValueError):
            replace(self.qs, case=replace(self.case, annotation="automatic-proxy"))

    def test_calibration_requires_held_out_physical_pieces_and_true_normal_full(self):
        self.assertEqual(threshold(tuple(self.cal(i, (float(i),)) for i in range(1, 21)), (self.case,)), 19.0)
        repeats = (self.cal(1, (0., 4., 2.)), self.cal(2, (1., 6., 3.), visibility="visible"))
        self.assertEqual(repeat_band(repeats, (self.case,)), 5.)
        with self.assertRaisesRegex(ValueError, "distinct held-out"):
            repeat_band((self.cal(1, (0., 1., 2.), piece=self.case.piece),), (self.case,))
        with self.assertRaisesRegex(ValueError, "distinct held-out"):
            threshold((self.cal(1, (1.,), image=self.case.image),), (self.case,))
        with self.assertRaisesRegex(ValueError, "distinct held-out"):
            threshold((self.cal(1, (1.,), split="design"),), (self.case,))
        with self.assertRaisesRegex(ValueError, "distinct held-out"):
            threshold((self.cal(1, (1.,), visibility="invisible"),), (self.case,))
        with self.assertRaisesRegex(ValueError, "distinct held-out"):
            threshold((self.cal(1, (1.,)), self.cal(2, (1.,), piece="cal-piece-1")), (self.case,))
        with self.assertRaisesRegex(ValueError, "number of calibration"):
            repeat_band((self.cal(1, (0., 1.)),), (self.case,))
        row = self.cal(1, (1.,))
        short_raw = row.full_results[0].result_for(row.request, "full") | {"k": 2, "selected": (0, 1)}
        short = replace(row, full_results=(self.record(row.request, "full", short_raw),))
        with self.assertRaisesRegex(ValueError, "frozen arm"):
            threshold((short,), (self.case,))

    def test_context_interaction_sign_and_no_seed_pseudoreplication(self):
        editor = make_editor(self.regions, without_defect(self.original, self.regions), self.features)
        q = self.qd
        tables = {}
        for arm, margin in (("neither", 1.0), ("d", 2.0), ("c", 3.0), ("both", 7.0)):
            tables[arm] = {(q.id, seed): self.row(q, "A", (margin, 0.), arm=arm,
                           comparison=self.pick(editor, seed, "factorial-near1")) for seed in SEEDS}
        out = Paired((q,), tables).factorial()
        self.assertEqual(out["effect"], 3.0)
        self.assertEqual(out["arm_means"], {"both": 7., "d": 2., "c": 3., "neither": 1.})
        self.assertEqual((out["units"], out["pieces"], out["images"]), (1, 1, 1))
        with self.assertRaisesRegex(ValueError, "unpaired"):
            Paired((q,), {**tables, "d": {(q.id, 42): tables["d"][q.id, 42]}})

    def test_transitions_joint_and_originally_right_denominator(self):
        before, after = {}, {}
        for seed in SEEDS:
            before[self.qd.id, seed] = self.row(self.qd, "B", (0., 1.), arm="full", seed=seed)
            before[self.qs.id, seed] = self.row(self.qs, "B", (0., 1.), arm="full", seed=seed)
            after[self.qd.id, seed] = self.row(self.qd, "A", (1., 0.), seed=seed)
            after[self.qs.id, seed] = self.row(self.qs, "A" if seed == 42 else "B", (0., 1.), seed=seed)
        paired = Paired((self.qd, self.qs), {"full": before, "original": after})
        changes = paired.transitions("full", "original")
        self.assertEqual(changes["gain"], 1.)
        self.assertAlmostEqual(changes["loss"], 1 / 3)
        self.assertAlmostEqual(changes["effect"], 1 / 3)
        self.assertAlmostEqual(changes["retention"], 2 / 3)
        joint = paired.joint("full", "original", {self.case.image: (self.qd.id, self.qs.id)})
        self.assertAlmostEqual(joint["effect"], 2 / 3)
        self.assertAlmostEqual(joint["joint_counts"]["original"]["both"], 2 / 3)
        self.assertEqual(joint["joint_counts"]["full"]["structure_only"], 1.)
        with self.assertRaises(ValueError):
            paired.joint("full", "original", {"another-view": (self.qd.id, self.qs.id)})

    def test_bootstrap_keeps_views_together_and_rejects_image_aliases(self):
        left = self.case
        right = replace(self.case, image="right", piece="right")
        units = {"a": left, "b": replace(left, image="other-left"),
                 "c": right, "d": replace(right, image="other-right")}
        out = cluster_interval({"a": 1., "b": -1., "c": -5., "d": 5.}, units)
        self.assertEqual(out["ci95"], (0., 0.))
        self.assertEqual(out["pieces"], 2)
        self.assertEqual(out["images"], 4)
        with self.assertRaises(ValueError):
            cluster_interval({"a": 0.}, units)
        alias = replace(self.case, piece="forged-second-piece")
        with self.assertRaisesRegex(ValueError, "multiple case"):
            cluster_interval({"a": 0., "b": 1.}, {"a": self.case, "b": alias})
        with self.assertRaisesRegex(ValueError, "multiple case"):
            Paired((self.qd, replace(self.qs, case=alias)), {"full": {}, "original": {}})

    def test_replay_preserves_initial_value_and_requests_all_arms_on_a_flip(self):
        q = self.qb
        key = q.id, 42
        before = self.row(q, "Yes", (0.25, 0.), arm="full", threshold_value=0.25)
        after = self.row(q, "Yes", (0.5, 0.), threshold_value=0.25)
        paired = Paired((q,), {"full": {key: before}, "original": {key: after}}, seeds=(42,))
        schedule = paired.replay_requests(0.)
        full_key, short_key = ("full", *key), ("original", *key)
        self.assertEqual(set(schedule), {full_key, short_key})
        self.assertIn("alarm-flip", schedule[short_key]["reasons"])
        self.assertIn("alarm-boundary", schedule[short_key]["reasons"])
        changed = self.row(q, "Yes", (0.5, 0.), arm="full", threshold_value=0.25)
        repeats = {full_key: (changed, before, changed), short_key: (after,) * 3}
        audit = paired.replay_audit(0., repeats)
        self.assertEqual(audit["unstable_questions"], [q.id])
        self.assertEqual(audit["by_arm"][full_key]["unrounded_scores"], (0.25, 0.5, 0.25, 0.5))
        self.assertFalse(paired.arms["full"][key].alarm)
        with self.assertRaisesRegex(ValueError, "complete prespecified schedule"):
            paired.replay_audit(0., {full_key: (before,) * 3})
        with self.assertRaisesRegex(ValueError, "bound to the initial"):
            paired.replay_audit(0., repeats | {full_key: (after,) * 3})

    def test_fixed_threshold_across_questions(self):
        another = self.question_as(self.qb, id="b2")
        arms = {
            arm: {(q.id, 42): self.row(q, "Yes", (0.5, 0.), arm=arm, threshold_value=t)
                  for q, t in ((self.qb, 0.), (another, 1.))}
            for arm in ("full", "original")
        }
        with self.assertRaisesRegex(ValueError, "one frozen threshold"):
            Paired((self.qb, another), arms, seeds=(42,))

    def test_readout_binds_exact_rows_and_structure_protection(self):
        selected = self.baselines[42].original
        alternate = tuple(sorted((set(selected) - {selected[0]}) | {max(set(range(self.case.grid.n)) - set(selected))}))
        raw = self.raw(self.case, alternate, self.qd.option_ids, "A", (1., 0.))
        with self.assertRaisesRegex(ValueError, "selected rows"):
            score(self.qd, self.record(self.qd.request, "original", raw), arm="original", comparison=self.baselines[42])
        with self.assertRaisesRegex(ValueError, "registered protected region"):
            self.row(self.question_as(self.qs, id="unregistered-structure"), "B", (0., 1.))
        short = self.row(self.qd, "A", (1., 0.))
        other = self.row(self.qd, "A", (1., 0.), arm="full")
        with self.assertRaisesRegex(ValueError, "frozen question, arm, case and seed"):
            Paired((self.qd,), {"full": {(self.qd.id, 42): short},
                               "original": {(self.qd.id, 42): other}}, seeds=(42,))

    def test_same_grid_and_options_cannot_relabel_a_host_record(self):
        original = self.qd
        other = self.question_as(self.qd, id="same-options-different-question")
        comparison = self.baselines[42]
        raw = self.raw(self.case, comparison.original, original.option_ids, "A", (1., 0.))
        record = self.record(original.request, "original", raw)
        self.assertTrue(score(original, record, arm="original", comparison=comparison).reading.correct)
        with self.assertRaisesRegex(ValueError, "different frozen request"):
            score(other, record, arm="original", comparison=comparison)
        with self.assertRaisesRegex(ValueError, "bound HostRecord"):
            score(other, raw, arm="original", comparison=comparison)
        with self.assertRaisesRegex(ValueError, "frozen image, prompt and request ID"):
            replace(original, request=other.request)

    def test_same_grid_calibration_raw_cannot_move_to_another_view(self):
        correct = self.cal(1, (0.25,))
        donor = self.cal(2, (7.,))
        transplanted = replace(correct, full_results=donor.full_results)
        with self.assertRaisesRegex(ValueError, "different frozen request"):
            threshold((transplanted,), (self.case,))
        with self.assertRaisesRegex(ValueError, "Calibration view does not match"):
            threshold((replace(correct, request=donor.request, full_results=donor.full_results),), (self.case,))
        self.assertEqual(threshold((correct,), (self.case,)), 0.25)

    def test_original_rows_cannot_change_across_seeds(self):
        q = self.qd
        old = self.baselines[42]
        initial = self.original
        changed = (initial - {min(initial)}) | {max(set(range(self.case.grid.n)) - initial)}
        new = self.pick(make_editor(self.regions, changed, self.features), 43, "full-vs-original")
        arms = {arm: {(q.id, comp.seed): self.row(q, "A", (1., 0.), arm=arm, comparison=comp)
                      for comp in (old, new)} for arm in ("full", "original")}
        with self.assertRaisesRegex(ValueError, "same original short set"):
            Paired((q,), arms, seeds=(42, 43))

    def normal_editor(self):
        case = replace(self.case, image="normal-view", piece="normal-piece", visibility="normal")
        normal = normal_regions(case, np.zeros_like(self.mask), sham_cells=(136, 137), geometry_ref="fixture:rule",
                                protected_questions=(), far=(), confirmed_normal=range(case.grid.n))
        return case, make_editor(normal, self.original, self.features)

    def inventory_rows(self, editor, name):
        return {(editor.regions.case.image, editor.selector, seed): self.pick(editor, seed, name) for seed in SEEDS}

    def test_inventory_binds_cases_selectors_and_budget(self):
        name = "defect-add"
        comparisons = self.inventory_rows(self.editor, name)
        rows = {
            (case, "other", seed): replace(row, selector="other", arms=(), reason="missing-match")
            for (case, _, seed), row in comparisons.items()
        }
        coverage = inventory((self.case,), comparisons | rows, ("uniform", "other"))
        self.assertEqual(coverage["total"], 1)
        self.assertEqual(coverage["selectors"]["uniform"]["eligible_count"], 1)
        self.assertEqual(coverage["selectors"]["other"]["eligible_count"], 0)
        self.assertEqual(coverage["common_eligible"], [])
        self.assertEqual(coverage["strata"][0]["scope"]["divisor"], 3)
        with self.assertRaisesRegex(ValueError, "eligibility records"):
            inventory((self.case,), {}, ("uniform", "other"))
        wrong_case = {(case, sel, seed): replace(row, case=replace(row.case, piece="incorrect"))
                      for (case, sel, seed), row in comparisons.items()}
        with self.assertRaisesRegex(ValueError, "frozen case and seed"):
            inventory((self.case,), wrong_case, ("uniform",))
        normal_case, normal = self.normal_editor()
        with self.assertRaisesRegex(ValueError, "visibility"):
            inventory((self.case, normal_case), comparisons | self.inventory_rows(normal, name), ("uniform",))
        other = make_editor(self.regions, sorted(self.original)[:budget(self.case.grid.n, 8)],
                            self.features, divisor=8, selector="other")
        with self.assertRaisesRegex(ValueError, "one comparison, budget"):
            inventory((self.case,), comparisons | self.inventory_rows(other, name), ("uniform", "other"))

    def test_normal_alarm_increase_is_a_correctness_loss(self):
        case, editor = self.normal_editor()
        q = self.question_as(self.qb, case=case, truth="No")
        baseline = self.pick(editor, 42, "full-vs-original")
        arms = {
            "full": {(q.id, 42): self.row(q, "No", (0., 1.), arm="full", comparison=baseline, threshold_value=0.)},
            "original": {(q.id, 42): self.row(q, "Yes", (1., 0.), comparison=baseline, threshold_value=0.)},
        }
        paired = Paired((q,), arms, seeds=(42,))
        alarms = paired.alarm_change("full", "original")
        self.assertEqual((alarms["rate"], alarms["effect"]), ("false_positive_rate", 1.))
        self.assertEqual(paired.transitions("full", "original", metric="threshold_correct")["loss"], 1.)
        with self.assertRaisesRegex(ValueError, "labelled correctness"):
            paired.transitions("full", "original", metric="alarm")

    def test_length_and_dose_strata_stay_separate(self):
        second = replace(self.case, image="second", piece="second")
        q1 = self.qd
        q2 = self.question_as(self.qd, id="d2", case=second)
        features = np.tile([1., 0.], (self.case.grid.n, 1))
        features[5] = [0., 1.]
        low_separation = make_editor(replace(self.regions, case=second), self.original, features)
        name = "background-full-remove"
        rows = [self.pick(editor, 42, name) for editor in (self.editor, low_separation)]
        self.assertNotEqual(rows[0].stratum.intervention_rows, rows[1].stratum.intervention_rows)
        arms = {arm: {(q.id, 42): self.row(q, "A", (1., 0.), arm=arm, comparison=row)
                      for q, row in zip((q1, q2), rows)} for arm in ("high-similarity", "ordinary")}
        with self.assertRaisesRegex(ValueError, "intervention lengths and dose"):
            Paired((q1, q2), arms, seeds=(42,))
        coverage = inventory((self.case, second),
                             self.inventory_rows(self.editor, name) | self.inventory_rows(low_separation, name),
                             ("uniform",))
        self.assertEqual(len(coverage["strata"]), 2)
        self.assertEqual(coverage["common_eligible"], sorted((self.case.image, second.image)))

        corner = np.zeros_like(self.mask)
        corner[0, 0] = True
        target = defect_regions(second, corner, protected_questions=(), far=())
        corner_editor = make_editor(target, self.original, self.features)
        name = "context-dose-near1"
        rows = [self.pick(editor, 42, name) for editor in (self.editor, corner_editor)]
        self.assertNotEqual(rows[0].stratum.dose_m, rows[1].stratum.dose_m)
        arms = {arm: {(q.id, 42): self.row(q, "A", (1., 0.), arm=arm, comparison=row)
                      for q, row in zip((q1, q2), rows)} for arm in ("dose-0", "dose-1")}
        with self.assertRaisesRegex(ValueError, "intervention lengths and dose"):
            Paired((q1, q2), arms, seeds=(42,))


    def test_same_dose_labels_can_hide_different_context_counts(self):
        second = replace(self.case, image="second", piece="second")
        questions = self.qd, self.question_as(self.qd, id="d2", case=second)
        rng = np.random.default_rng(127)
        pool = np.arange(self.case.grid.n)
        weight = 1. + 20 * ((pool // 16 >= 8) & (pool % 16 >= 8))
        picks = [rng.choice(pool, len(self.original), replace=False, p=weight / weight.sum()) for _ in range(5)]
        name = "context-dose-near1"
        rows = [self.pick(make_editor(replace(self.regions, case=q.case), initial, self.features), 42, name)
                for q, initial in zip(questions, picks[3:])]
        self.assertEqual([row.stratum.dose_m for row in rows], [7, 7])
        self.assertEqual([dict(row.actual_doses)["dose-0"] for row in rows], [3, 1])
        arms = {arm: {(q.id, 42): self.row(q, "A", (1., 0.), arm=arm, comparison=row)
                      for q, row in zip(questions, rows)} for arm in ("dose-0", "dose-1")}
        with self.assertRaisesRegex(ValueError, "intervention lengths and dose"):
            Paired(questions, arms, seeds=(42,))


if __name__ == "__main__":
    unittest.main()
