"""CPU checks of the record stores, the three binary readings, the summary joins and the swap plan."""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import tempfile
import unittest

import torch

from e002 import nested, scoring, summarize
from e002.config import NO, YES
from e002.records import Store
from e002.runlog import Ledger, stage

RUN = Path(os.environ["E002_RUN"]) if os.environ.get("E002_RUN") else None
if RUN:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    from e002.acceptance import label_audit, parse_rule
    from e002.cohort import Sample, facts
    SAMPLE = Sample()


def record(arm, question, text, variant="base", first=YES, truth=None):
    return dict(question_id=question["question_id"], arm=arm, variant=variant, answer=dict(text=text, first_token=first),
                truth_letter=truth or question["truth_letter"], small_batch=question["small_batch"],
                kind=question["kind"], role=question["role"])


class Readings(unittest.TestCase):
    def test_binary_readings(self):
        answer = lambda text, first=YES: dict(text=text, first_token=first)
        self.assertEqual(scoring.binary_reading(answer("Yes."), "strict"), None)
        self.assertEqual(scoring.binary_reading(answer("Yes."), "period"), "Yes")
        self.assertEqual(scoring.binary_reading(answer(" Yes "), "strict"), "Yes")
        self.assertEqual(scoring.binary_reading(answer("no!!"), "period"), None)
        self.assertEqual(scoring.binary_reading(answer("Maybe", NO), "first-token"), "No")
        self.assertEqual(scoring.binary_reading(answer("No", 9707), "first-token"), None)
        with self.assertRaises(ValueError):
            scoring.binary_reading(answer("Yes"), "lenient")

    def test_outcome_states(self):
        question = dict(kind="binary", role="normal", truth_letter="No", options={}, menu={})
        self.assertEqual(scoring.outcome(question, dict(text="No.", first_token=NO), "period"),
                         dict(parsed="No", valid=True, correct=True, state="correct", false_alarm=False, miss=False))
        yes = scoring.outcome(question, dict(text="Yes", first_token=YES), "strict")
        self.assertEqual((yes["state"], yes["false_alarm"]), ("wrong", True))
        invalid = scoring.outcome(question, dict(text="Maybe", first_token=NO), "strict")
        self.assertEqual((invalid["state"], invalid["correct"]), ("invalid", False))
        choice = dict(kind="type", role="visible", truth_letter="A", options={"A": "Pit", "B": "No visible defect"},
                      menu={"A": "AK", "B": scoring.NONE})
        self.assertEqual(scoring.outcome(choice, dict(text="A", first_token=32))["state"], "correct")
        self.assertEqual(scoring.outcome(choice, dict(text="b", first_token=33))["state"], "invalid")
        normal = dict(choice, role="normal", truth_letter="B")
        self.assertEqual(scoring.outcome(normal, dict(text="A", first_token=32))["state"], "other")
        self.assertEqual(scoring.outcome(normal, dict(text="B", first_token=33))["state"], "none")

    def test_table_has_denominators_and_majority(self):
        rows = [dict(arm="a", variant="base", kind="binary", role="normal", truth="No", correct=c, state="correct" if c else "wrong",
                     false_alarm=not c, miss=False, invalid=False) for c in (True, True, False)]
        rows += [dict(arm="a", variant="r2", kind="binary", role="normal", truth="No", correct=True, state="correct",
                      false_alarm=False, miss=False, invalid=False)]
        entry, = scoring.table(rows, ["a"], by=("role",))
        self.assertEqual((entry["n"], entry["correct"], entry["accuracy"], entry["false_alarms"]), (3, 2, 0.6667, 1))
        self.assertEqual((entry["majority_letter"], entry["majority"]), ("No", 1.0))


class Stores(unittest.TestCase):
    def test_store_skips_failed_and_rejects_duplicates(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "s.jsonl"
            store = Store(path)
            store.put(("a", "x"), dict(arm="a"), status="failed")
            self.assertFalse(store.has("a", "x"))
            store.put(("a", "x"), dict(arm="a"))
            self.assertTrue(store.has("a", "x"))
            self.assertEqual(store.counts, {"a": 1})
            with self.assertRaises(ValueError):
                Store(path).put(("a", "x"), dict(arm="a"))
            self.assertEqual(sum(1 for _ in Store(path).all()), 2)
            self.assertEqual(Store(path).counts, {"a": 1})

    def test_store_refuses_nan(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                Store(Path(folder) / "s.jsonl").put(("a",), dict(arm="a", value=float("nan")))

    def test_stage_records_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            ledger = Ledger("t", run=Path(folder))
            with self.assertRaises(RuntimeError):
                with stage(ledger, items=0):
                    ledger.add(items=1)
                    raise RuntimeError("boom")
            ledger = Ledger("t", run=Path(folder))
            with stage(ledger):
                ledger.notes(items=2)
            with open(Path(folder) / "logs" / "timing.jsonl") as stream:
                events = [json.loads(line) for line in stream]
            self.assertEqual([e["event"] for e in events], ["start", "end", "start", "end"])
            self.assertEqual((events[1]["status"], events[1]["counts"]["items"], "boom" in events[1]["notes"]["error"]), ("failed", 1, True))
            self.assertEqual((events[3]["status"], events[3]["notes"]), ("passed", {"items": 2}))


class Plan(unittest.TestCase):
    class Features:
        def __init__(self, native, adapted, dev):
            self.native, self.adapted, self.dev = native, adapted, dev

        def select(self, view, arm):
            order = self.native if arm == "q16-global" else self.adapted
            return dict(order=order, cells=sorted(order))

        def scores(self, view, arm):
            return torch.tensor(self.dev)

    def plan(self, native, adapted, dev):
        stub = nested.Nested.__new__(nested.Nested)
        stub.features = self.Features(native, adapted, dev)
        return stub.four_group_plan("v")

    def test_four_group_plan_follows_the_rule(self):
        native, adapted = list(range(72)), list(range(60, 576))[:72]
        plan = self.plan(native, adapted, [float(c) for c in range(576)])
        self.assertEqual((plan["A"], plan["B"], plan["dropped"]), (0, 72, 71))
        self.assertEqual(len(plan["base70"]), 70)
        self.assertNotIn(0, plan["base70"])
        self.assertNotIn(71, plan["base70"])
        self.assertTrue(set(plan["base70"]) <= set(native))
        union = set(native) | set(adapted)
        self.assertNotIn(plan["U"], union)
        self.assertNotIn(plan["V"], union | {plan["U"]})
        self.assertEqual(plan["ranks"], dict(A_in_global=1, B_in_ad_compare=13))
        import math
        def cost(c, target):
            distance = lambda x: math.hypot(*divmod(x, 24)) / math.hypot(23, 23)
            return abs(round(c/575, 4) - round(target/575, 4)) + abs(distance(c) - distance(target))
        outside = set(range(576)) - union
        for key, reference in (("U", 0), ("V", 72)):
            chosen = min(outside, key=lambda i: (cost(i, reference), i))
            self.assertEqual(plan[key], chosen)
            self.assertEqual(plan["match"][key]["objective"], round(cost(chosen, reference), 6))
            outside.remove(chosen)

    def test_answer_token_ids(self):
        from e002.main_table import candidates
        self.assertEqual(candidates(dict(kind="type",options=dict.fromkeys("ABCDEFGHI"))),list(range(32,41)))
        self.assertEqual(candidates(dict(kind="binary")), [9454,2753])

    def test_four_group_plan_reports_a_missing_cell(self):
        plan = self.plan(list(range(72)), list(range(60)), [0.0] * 576)
        self.assertEqual(plan["missing"], "B")

    def test_compare_orders(self):
        same = nested.compare_orders([3.0, 2.0, 1.0], [30.0, 20.0, 10.0], ks=(1, 2))
        self.assertEqual((same["spearman"], same["overlap"]), (1.0, {"1": 1, "2": 2}))
        flipped = nested.compare_orders([3.0, 2.0, 1.0], [10.0, 20.0, 30.0], ks=(1,))
        self.assertEqual((flipped["spearman"], flipped["overlap"]["1"]), (-1.0, 0))
        self.assertIsNone(nested.compare_orders([1.0, 1.0], [1.0, 2.0])["spearman"])


@unittest.skipUnless(RUN, "needs E002_RUN with the frozen sample")
class Frozen(unittest.TestCase):
    def test_labels_audit_passes(self):
        audit = label_audit(SAMPLE)
        self.assertTrue(audit["passed"], audit["problems"])
        self.assertEqual(audit["questions"], 213)

    def test_shifted_question_keeps_its_base_id_and_remaps_the_truth(self):
        from e002.main_table import asked_questions
        from e002.questions import letter, shift_menu
        visible = [item for pair in SAMPLE.small_pairs() for _, item in SAMPLE.sides(pair) if item["role"] == "visible"]
        location = next(q for item in visible for q in SAMPLE.questions_of(item["view_id"]) if q["kind"] == "location")
        item = SAMPLE.items[location["view_id"]]
        shifted = [q for q in asked_questions(SAMPLE, item, "shift") if q["kind"] == "location"]
        self.assertEqual(len(shifted), 1)
        shifted = shifted[0]
        self.assertEqual(shifted["question_id"], location["question_id"])
        self.assertEqual(shifted["asked_id"], location["question_id"] + "::reordered")
        self.assertEqual(shifted["menu"], shift_menu(location["menu"]))
        self.assertEqual(shifted["truth_letter"], letter(shift_menu(location["menu"]), location["truth_semantic"]))
        self.assertNotEqual(shifted["truth_letter"], location["truth_letter"])
        self.assertEqual([q["kind"] for q in asked_questions(SAMPLE, item, "r2")], ["binary"])

    def test_summary_scores_a_shifted_answer_against_the_remapped_truth(self):
        question = next(q for q in SAMPLE.questions if q["small_batch"] and q["kind"] == "location" and q["role"] == "visible")
        from e002.questions import letter, shift_menu
        moved = letter(shift_menu(question["menu"]), question["truth_semantic"])
        base = record("arm", question, question["truth_letter"])
        good = record("arm", question, moved, variant="shift")
        bad = record("arm", question, question["truth_letter"], variant="shift", truth=moved)
        records, questions = summarize.load(SAMPLE, "strict", [base, good, bad])
        rows = summarize.flatten(records, questions)
        self.assertEqual(sorted((r["variant"], r["correct"]) for r in rows), [("base", True), ("shift", False), ("shift", True)])
        self.assertNotIn(question["question_id"] + "::shift", [r["question_id"] for r in rows if r["variant"] == "base"])

    def test_variant_table_pairs_base_with_variant_per_arm(self):
        question = next(q for q in SAMPLE.questions if q["small_batch"] and q["kind"] == "binary")
        records = [record("a", question, "No", first=NO), record("b", question, "Yes"), record("a", question, "Yes", variant="r2"),
                   record("b", question, "Yes", variant="r2")]
        self.assertEqual(question["truth_letter"], "No")
        _, questions = summarize.load(SAMPLE, "first-token", records)
        with tempfile.TemporaryDirectory() as folder:
            summarize.variants(records, questions, "first-token", Path(folder))
            with open(Path(folder) / "variants.csv", newline="") as stream:
                rows = list(csv.DictReader(stream))
        self.assertEqual({(r["arm"], r["rescued"], r["lost"], r["same_answer"], r["n"]) for r in rows if r["variant"] == "r2"},
                         {("a", "0", "1", "0", "1"), ("b", "0", "0", "1", "1")})

    def test_shift_semantics_and_global_overlay_reference(self):
        from e002.questions import reordered
        from e002.overlays import cases
        q = next(q for q in SAMPLE.questions if q["small_batch"] and q["kind"] == "type")
        raw = [record("qwen", q, q["truth_letter"]), record("qwen", q, reordered(q)["truth_letter"], variant="shift")]
        rows, facts_ = summarize.load(SAMPLE, "strict", raw)
        with tempfile.TemporaryDirectory() as folder:
            summarize.variants(rows, facts_, "strict", Path(folder))
            with open(Path(folder) / "variants.csv", newline="") as stream:
                item = next(csv.DictReader(stream))
            self.assertEqual((item["same_answer"], item["same_letter_or_token"]), ("1","0"))
        q = next(q for q in SAMPLE.questions if q["kind"]=="binary" and q["truth_letter"]=="No")
        def fake(arm, answer):
            return dict(q, arm=arm, variant="base", selection={"query_cells":[1]},
                        answer={"first_token":YES if answer=="Yes" else NO, "text":answer})
        rows = [fake("q16-global","Yes"),fake("div","No"),fake("ad-compare","No")]
        for data in (rows, rows[::-1]):
            self.assertEqual(len(cases(data)["div"]["rescued"]), 1)

    def test_parse_rule_switches_to_the_first_token_over_the_threshold(self):
        binary = [q for q in SAMPLE.questions if q["small_batch"] and q["kind"] == "binary"]
        records = [record(arm, q, "Yes." if q["truth_letter"] == "Yes" else "No.") for arm in summarize.ALL_ARMS for q in binary]
        decision = parse_rule(records)
        self.assertEqual((decision["primary"], decision["complete_small_batch"], decision["worst_strict_invalid_rate"]), ("first-token", True, 1.0))
        self.assertEqual(decision["arms"]["qwen"]["invalid"], {"strict": 8, "period": 0, "first-token": 0})
        plain = [dict(r, answer=dict(text=r["answer"]["text"].rstrip("."), first_token=r["answer"]["first_token"])) for r in records]
        self.assertEqual(parse_rule(plain)["primary"], "strict")

    def test_question_facts_carry_coverage(self):
        facts_ = facts(SAMPLE)
        visible = next(q for q in SAMPLE.questions if q["role"] == "visible")
        self.assertEqual(sum(len(row) for row in facts_[visible["question_id"]]["coverage"]), 576)
        self.assertGreater(sum(sum(row) for row in facts_[visible["question_id"]]["coverage"]), 0)


if __name__ == "__main__":
    unittest.main()
