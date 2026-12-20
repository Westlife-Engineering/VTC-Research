"""Check the anonymous baseline and background summaries using in-memory receipts."""

from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from ivt.spec import digest

import background_cases as cases
from diagnostics.editplan import DIVISORS, SELECTORS
from diagnostics.operators import SEEDS


def _item(index, full, short, *, visibility="visible", with_location=True, qualified=True, extra_defect=False):
    name = f"do-not-export-view-{index}"
    plans, traces, paths = [], [], {"full": None}
    answers = {"full": {"nt": 1, "raw_response": full}}
    for selector, divisor in product(SELECTORS, DIVISORS):
        k = 576 // divisor
        prefix = f"private-path-{selector}-{divisor}"
        original = list(range(k))
        paths[prefix] = original
        plans.append(dict(selector=selector, divisor=divisor, path_id=prefix))
        answers[prefix] = {"nt": 1, "raw_response": short}
        for i, seed in enumerate(SEEDS):
            eligible = qualified is True or qualified == seed
            m = int(eligible)
            arms, matches = [], []
            if eligible:
                matches.append(dict(target=5 + i, ordinary=8 + i))
                for role, removed, raw in (("high-similarity", 5 + i, "A" if i < 2 else "A."),
                                           ("ordinary", 8 + i, "A" if i > 0 else "B")):
                    path = f"{prefix}-{seed}-{role}"
                    arms.append(dict(name=role, path_id=path))
                    paths[path] = sorted(set(original) - {removed} | {250 + i})
                    answers[path] = {"nt": 1, "raw_response": raw}
            traces.append(dict(selector=selector, divisor=divisor, name=cases.COMPARISON,
                               seed=seed, arms=arms, matches=matches, m=m, k=k,
                               reason=None if eligible else "no-match", original_path_id=prefix,
                               anchor_path_id=prefix))
    plan = dict(
        view_id=name, case=dict(split="design", annotation="automatic-proxy", visibility=visibility),
        starts=plans, trace=traces, unique=paths,
        regions=dict(target=[0, 574, 575] if extra_defect else [0, 575],
                     near1=[1], near2=[2], far=[3], protected=[4]),
        pools=dict(background_candidates=[5, 6, 7], background_controls=[8, 9, 10, 250, 251, 252]),
    )
    questions = [dict(kind=kind, truth="A", labels=["A", "B"], answers=answers.copy(),
                      question_id=f"do-not-export-question-{index}")
                 for kind in (("type", "location") if with_location else ("type",))]
    return dict(plan=plan, questions=questions)


def _summarize(items):
    items = tuple(items)
    return cases.summarize(items, {item["plan"]["view_id"] for item in items
                                   if item["plan"]["case"]["visibility"] == "visible"})


def _group(rows, mode, kind="type"):
    return next(row for row in rows if
                (row["transition"], row["selector"], row["k"], row["kind"]) == (mode, "uniform", 72, kind))


class BackgroundCasesTests(TestCase):
    def test_design_denominators_preserve_flips_agreement_and_missing_truth(self):
        items = [_item(0, "B", "A"), _item(1, "A", "B", with_location=False),
                 _item(2, "A", "A", qualified=False), _item(3, "A.", "A.", qualified=42),
                 _item(4, "A", "A", visibility="normal")]
        rows, cases_table = _summarize(items)
        self.assertEqual(len(rows), 3 * 2 * 2 * 6)
        self.assertEqual(len(cases_table), 12)
        all_types = _group(rows, "all")
        self.assertEqual([_group(rows, label)["n_views"] for label in cases.TRANSITIONS.values()], [1, 1, 1, 1])
        self.assertEqual((all_types["n_views"], all_types["n_baseline"], all_types["n_eligible"],
                          all_types["n_some_eligible_seeds"], all_types["n_no_eligible_seed"],
                          all_types["n_paired"]), (4, 4, 2, 1, 1, 2))
        self.assertEqual((all_types["b_correct_views"], all_types["matched_correct_views"],
                          all_types["b_minus_matched_pp"]), (4/3, 4/3, 0))
        self.assertEqual((all_types["matched_to_b_gained_views"], all_types["matched_to_b_lost_views"]), (2/3, 2/3))
        self.assertIsNone(_group(rows, "right_to_right")["b_minus_matched_pp"])
        missing = _group(rows, "baseline_unavailable", "location")
        self.assertEqual((missing["n_views"], missing["n_questions"], missing["n_eligible"],
                          missing["n_eligible_with_question"], missing["n_paired"]), (1, 0, 1, 0, 0))

    def test_case_choice_ignores_edits_input_order_and_eligibility(self):
        items = [_item(0, "B", "A"), _item(1, "B", "A", extra_defect=True, qualified=False),
                 _item(2, "A", "B")]
        group_keys = ("uniform", 72, "type")
        _, first = _summarize(items)
        selected = min(items[:2], key=lambda item: digest(("e002-background-cases-v1", "type", "uniform", 72,
                                                            item["plan"]["view_id"])))
        expected_total = len(selected["plan"]["regions"]["target"])
        selection = next(row for row in first if row[:3] == group_keys)
        self.assertIn(f"D 1/{expected_total}", selection[3])
        self.assertIn("D 1/2", selection[4])
        edited = [path for path in items[0]["plan"]["unique"] if "high-similarity" in path]
        for path in edited:
            items[0]["questions"][0]["answers"][path] = {"nt": 1, "raw_response": "private prediction"}
        _, changed = _summarize(reversed(items))
        self.assertIn(f"D 1/{expected_total}", next(row for row in changed if row[:3] == group_keys)[3])
        with TemporaryDirectory() as tmp:
            report = Path(tmp) / "cases.md"
            cases._write_cases(report, changed, "quick")
            text = report.read_text()
            self.assertIn("Full 错 → 短集对", text)
            self.assertIn("Full 对 → 短集错", text)
            for secret in ("do-not-export", "private-path", "private prediction"):
                self.assertNotIn(secret, text)
        _, sparse = _summarize(items[:2])
        self.assertEqual(next(row for row in sparse if row[:3] == group_keys)[4], "缺格（0 件）")

    def test_missing_initial_does_not_disqualify_the_edit_or_become_a_wrong_answer(self):
        item = _item(0, "B", "A")
        del item["questions"][0]["answers"]["private-path-uniform-8-42-high-similarity"]
        row = _group(_summarize([item])[0], "wrong_to_right")
        self.assertEqual((row["n_eligible"], row["n_eligible_missing_initial"], row["n_paired"]), (1, 1, 0))
        self.assertIsNone(row["b_correct_views"])

    def test_reject_unmatched_fillers_or_sealed_split(self):
        item = _item(0, "B", "A")
        arm = "private-path-uniform-8-42-ordinary"
        item["plan"]["unique"][arm][-1] = 251
        with self.assertRaisesRegex(ValueError, "matched swaps and shared fillers"):
            _summarize([item])
        item["plan"]["case"]["split"] = "sealed-review"
        with self.assertRaisesRegex(ValueError, "automatic design panel"):
            _summarize([item])

    def test_cli_rejects_sealed_inputs_before_opening_panel(self):
        args = cases.auto_joint._parser().parse_args(
            ["--runs", "r", "--output", "o", "--scope", "all", "--panel-sha256", "d" * 64,
             "--calibration-sha256", "c" * 64, "--e001-runs", "e1", "--final-sha256", "f" * 64,
             "--receipts-evidence", "e2", "--receipts-evidence-sha256", "e" * 64])
        with patch.object(cases.receipts, "reviewed_panel") as opened:
            with self.assertRaisesRegex(ValueError, "verified design receipts"):
                cases._launch(args)
        opened.assert_not_called()
