"""Synthetic tests for paired-menu binding diagnostics."""
from collections import Counter, defaultdict
import unittest

from lt.binding_audit import choice, observation, paired, rank, state, tabulate
from lt.score_io import NONE

if __package__:
    from .test_score import pick, predictions, view
else:
    from test_score import pick, predictions, view


class BindingTest(unittest.TestCase):
    def setUp(self):
        self.positive = view(1, "visible", 102)
        self.negative = view(2, "normal", 0)
        self.pred = {}
        for r in (self.positive, self.negative):
            for p in predictions([r]):
                q = r["questions"][p["field"]]
                p.update(option_order=list(q["option_ids"].values()))
                self.pred[p["question_id"]] = p
        self.freq = dict(type=Counter(AK=12, HS=4), loc=Counter({"upper-left": 16, "lower-left": 5}),
                         slot=Counter(A=2, B=10, C=3, D=7, E=1))

    def result(self):
        return observation(self.positive, self.negative, self.pred, self.freq)

    def change(self, qid, key, score=2):
        p = self.pred[qid]
        i = p["option_order"].index(key)
        p["logits"][i], p["pred"] = score, "ABCDEFGHI"[i]

    def test_block_pairing_ignores_repeated_prompts_between_blocks(self):
        rows = []
        for n in range(2):
            block = [view(4*n+i, state, 0) for i,state in enumerate(("normal", "visible", "invisible", "visible"))]
            for r in block[:2]:
                r["questions"]["binding"]["prompt"] += "1"
            rows.extend(block)
        self.assertEqual([(p["group_id"], n["group_id"]) for p,n in paired(rows)],
                         [("group1","group0"), ("group3","group2"), ("group5","group4"), ("group7","group6")])
        rows[1]["questions"]["binding"]["prompt"] = rows[3]["questions"]["binding"]["prompt"]
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            list(paired(rows))

    def test_rare_class_and_prior(self):
        info, m, tags = self.result()
        self.assertEqual(info["prior"], "AK@upper-left")
        self.assertTrue(m["direct"] and m["singles"] and m["both_correct"])
        self.assertTrue(m["prior_loc"] and not m["prior_type"] and not m["slot"])
        self.assertIn("rare", tags)
        self.assertIn("all_concrete", tags)

    def test_restriction_can_make_both_correct(self):
        self.change("1:type", "ZW")
        self.change("1:loc", "upper-right")
        info, m, _ = self.result()
        self.assertEqual(info["attr_state"], "both_wrong")
        self.assertTrue(m["concrete_outside"] and m["menu"] and m["forced"])
        self.assertFalse(m["singles"] or m["full"])
        self.assertEqual(m["type_forced_rank"], 2)

    def test_direct_mismatch_and_invalid(self):
        self.change("1:binding", "HS@lower-left")
        info, m, tags = self.result()
        self.assertEqual(info["binding_state"], "loc_wrong")
        self.assertTrue(m["concrete_mismatch"] and m["type_agree"] and not m["loc_agree"])
        self.assertIn("in_menu_concrete", tags)
        self.pred["1:binding"]["pred"] = " A"
        info, m, tags = self.result()
        self.assertTrue(m["nonanswer"] and not m["binding_alarm"])
        self.assertNotIn("all_concrete", tags)
        self.assertEqual(info["binding_state"], "invalid")

    def test_rejected_direct_retains_forced_diagnostic(self):
        self.change("1:binding", NONE)
        self.change("1:vis", "No")
        info, m, tags = self.result()
        self.assertTrue(m["forced"] and m["same_answer"] and not m["direct"])
        self.assertFalse(m["both_correct"] or m["vis_menu"] or m["binding_gate_menu"])
        self.assertIn("vis_no", tags)
        self.assertNotIn("binding_alarm", tags)
        self.assertEqual(info["binding_state"], "none")

    def test_negative_control_is_against_positive_truth(self):
        self.change("2:binding", "HS@upper-left")
        _, m, _ = self.result()
        self.assertTrue(m["negative_forced"] and m["same_answer"] and m["negative_alarm"])
        self.assertFalse(m["both_correct"] or m["negative_direct"])

    def test_pair_delta_and_ties(self):
        self.assertEqual(choice({"B": 4, "A": 4}, {"A","B"}), ("B", True))
        self.assertEqual(rank({"A": 4, "B": 4}, "A"), 1.5)
        self.assertEqual(state("HS", NONE, ("HS","upper-left")), "type_only")
        self.change("1:type", "AK")
        tables = defaultdict(list)
        tabulate([self.result()], "arm", "dev", 20, 21, tables)
        diff = pick(tables["paired"], subset="visible", left="forced", right="menu")
        self.assertEqual([diff[k] for k in ("rescued","lost","delta","lo")], [1,0,1,None])
