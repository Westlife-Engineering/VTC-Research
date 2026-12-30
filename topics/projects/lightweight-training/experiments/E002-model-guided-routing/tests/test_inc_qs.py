"""CPU-only contracts for the fixed-gate QS rule and semantic controls."""
import csv
import hashlib
from pathlib import Path
import tempfile
import unittest

from e002 import inc_qs as q
from e002.questions import body, reordered


def scores(qs=-1., yw=-3.):
    return {k: {"QS":qs, "YW":yw, "HS":0.}.get(k, -4.) for k in q.CODES}


def example(shift=False, support="R1"):
    menu = dict(zip("ABCDEFGHI", (*q.CODES, q.NONE)))
    base = dict(menu=menu, body=body("type",menu), question_id="item::type", view_id="item",
                camera="C2", product="one", pair_id="pair", kind="type", role="visible",
                truth_letter="F", truth_semantic="QS", prefix="prefix")
    prompt = reordered(base) if shift else base
    var = "shift" if shift else ("r2" if support == "R2" else "base")
    logits = dict(scores(), **{q.NONE:-2.})
    pred = next(a for a,c in prompt["menu"].items() if c == "HS")
    z = dict(prompt, arm="late24.avg64", support=support, variant=var, status="passed",
             asked_id=prompt["question_id"], question_id=base["question_id"],
             key=["late24.avg64", var, base["question_id"]],
             input=dict(rows_query=24, rows_ref=64),
             body_sha256=hashlib.sha256(prompt["body"].encode()).hexdigest(),
             scores={a:logits[c] for a,c in prompt["menu"].items()},
             answer=dict(text=pred, ids=[1], first_token=1, library_token=1, bf16_tie=False, decode_ok=True))
    return z, base


class RerankTests(unittest.TestCase):
    def test_strict_boundary_and_shift_invariance(self):
        self.assertEqual(q.choose(scores(yw=-2.), "HS", "minus_YW"), "HS")
        self.assertEqual(q.choose(scores(), "HS", "minus_YW"), "QS")
        self.assertEqual(q.choose(scores(), "HS", "plus_1"), "HS")
        self.assertEqual(q.choose(scores(), "HS", "minus_HS"), "HS")
        for method in q.METHODS:
            shifted = {c:x+42 for c,x in scores().items()}
            self.assertEqual(q.choose(shifted, "HS", method), q.choose(scores(), "HS", method))

    def test_frozen_gate_and_symmetric_negative_control(self):
        for method in q.METHODS:
            for existing in (q.NONE, "invalid"):
                self.assertEqual(q.choose(scores(), existing, method), existing)
        self.assertEqual(q.choose(scores(-3.,-1.), "HS", "minus_YW"), "HS")
        self.assertEqual(q.choose(scores(-3.,-1.), "HS", "symmetric"), "YW")

    def test_same_unlabeled_margin_never_split(self):
        inputs = [(scores(), "HS"), (scores(yw=-2.), "HS"), (scores(), q.NONE)]
        fit = q.match_switches(inputs)
        self.assertEqual((fit["eligible"], fit["target"], fit["achieved"]), (2,1,0))
        other = q.match_switches([(scores(), "HS")])
        self.assertEqual(q.choose(scores(), "HS", "parent_constant", other["bonus"]), "QS")

    def test_menu_and_support_recovery(self):
        for shift,support in ((False,"R1"),(True,"R1"),(False,"R2")):
            z, base = example(shift, support)
            rec = q.parse_row(z, base, {}, z["arm"])
            self.assertEqual((rec["actual"], rec["best"], rec["scores"]), ("HS","HS",scores()))
            self.assertEqual(q.measures(rec, "minus_YW", 0)["saved"], 1)
            z["scores"]["A"] = float("nan")
            with self.assertRaisesRegex(ValueError, "scores"):
                q.parse_row(z, base, {}, z["arm"])

    def test_bad_menu_rejected_and_invalid_stays_wrong(self):
        z, base = example(True)
        z["answer"]["text"] += "."
        row = q.parse_row(z, base, {}, z["arm"])
        r = q.measures(row, "minus_YW", 0)
        self.assertEqual((r["invalid"], r["correct"], r["forced_correct"]), (1,0,1))
        z["body_sha256"] = "bad"
        with self.assertRaisesRegex(ValueError, "menu"):
            q.parse_row(z, base, {}, z["arm"])

    def test_pairing_partial_menu_and_product_omission(self):
        z, base = example()
        row = q.parse_row(z, base, {}, z["arm"])
        wrong = dict(row, truth="HS", product="two", question_id="second")
        samples = {("late24.avg64","R1","base"): {"item::type":row, "second":wrong},
                   ("late24.avg64","R1","shift"): {"item::type":row}}
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            coverage = q.report(samples, [1,2], {"late24.avg64":{"bonus":0}}, d)
            self.assertEqual(coverage[1]["missing"], 1)
            def get(name, **wanted):
                with (d / (name + ".csv")).open() as f:
                    items = [r for r in csv.DictReader(f) if r["method"] == "minus_YW"
                             and all(r[k] == x for k,x in wanted.items())]
                    self.assertEqual(len(items), 1)
                    return items[0]
            v = get("main", variant="base", group="all")
            self.assertEqual((v["n"], v["saved"], v["lost"], v["net"]), ("2","1","1","0"))
            self.assertEqual(get("main",variant="base",group="truth_YW")["n"], "0")
            self.assertEqual(get("menus",role="visible")["both"], "1")
            self.assertEqual(get("minus_product",variant="base",omitted="one")["net"], "-1")


if __name__ == "__main__":
    unittest.main()
