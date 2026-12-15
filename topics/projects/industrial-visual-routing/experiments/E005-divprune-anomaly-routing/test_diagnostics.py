"""Small diagnostic and decision checks, independent of the CUDA execution."""

import gzip
import itertools
import json
import unittest
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import diagnostics
import intervals
import paired_checks
import evaluate
from protocol import hashfile

from diagnostics import adjacent, band, decompose, moves, neighbors, transition
from summarize_results import gates


class DiagnosticsTest(unittest.TestCase):
    def test_spatial(self):
        self.assertEqual(neighbors(23), {22, 46, 47})
        self.assertEqual(len(neighbors(25)), 8)
        self.assertEqual(adjacent(list(range(192))), {32: 31, 64: 63, 192: 191})
        no_neighbors = [i * 24 + j for i in range(0, 24, 2) for j in range(0, 24, 2)]
        self.assertEqual(adjacent(no_neighbors), {32: 0, 64: 0})

    def test_score_threshold_symmetry(self):
        for s, t, a, b in itertools.product([-1.0, 0.0, 1.0], repeat=4):
            x, y = decompose(s, t, a, b)
            self.assertEqual(x + y, int(s > a) - int(t > b))
            self.assertEqual(decompose(t, s, b, a), (-x, -y))
        self.assertEqual(decompose(1.0, 0.0, 0.0, 1.0), (0.5, 0.5))
        self.assertEqual(decompose(0.0, 0.0, 0.0, -1.0), (0.0, -1.0))
        self.assertEqual(
            [band(k) for k in (-0.05, 0.0, 0.05)],
            ["loss_ge_5pp", "within_5pp", "gain_ge_5pp"],
        )

    def test_numeric_proximity_is_strict_and_separate_from_ties(self):
        self.assertEqual(
            [diagnostics.proximity(x) for x in (-1e-6, -1e-9, -0.0, 0.0, 1e-9, 1e-6)],
            ["far", "near_below", "equal", "equal", "near_above", "far"],
        )

    def test_first_change(self):
        row = Counter()
        diagnostics.first_change(row, [0, 23, 1], [0, 1, 7], 2, {1})
        diagnostics.first_change(row, [0, 23, 1], [0, 1, 7], 2, {1, 23})
        diagnostics.first_change(row, [0, 23, 1], [0, 23, 1], None, {1})
        self.assertEqual(row["n"], 3)
        self.assertEqual(row["changed"], 2)
        self.assertEqual(row["right_only"], 1)
        self.assertEqual(row["both"], 1)
        self.assertEqual(row["displaced_target_returns"], 2)
        self.assertEqual(row["replacement_target_absent_in_ST"], 1)
        with self.assertRaisesRegex(ValueError, "earlier neighbor"):
            diagnostics.first_change(Counter(), [0, 1], [0, 23], 2, {23})

    def test_moves(self):
        c = Counter()
        for left, right in [
            (True, False),
            (True, False),
            (True, True),
            (False, True),
            (False, False),
        ]:
            transition(c, left, right)
        self.assertEqual(
            moves(c), dict(n=5, both=1, left_only=2, right_only=1, neither=1, net=1)
        )

    def test_complete_diagnostic_matrix(self):
        labels = {m: (m, 0.0) for m in ("D", "V", "AN", "ST", "DY", "SP")}
        base = dict(
            source="VisA",
            split="test",
            category="product",
            group_id="n",
            sha256="image",
        )
        normal = dict(base, id="n", gold=0)
        small = dict(
            base,
            id="s",
            group_id="s",
            gold=1,
            micro=True,
            target=[[0], [1.0]],
            components=[dict(grid=[[0], [1.0]])],
        )
        large = dict(
            base,
            id="l",
            group_id="l",
            gold=1,
            micro=False,
            target=[[0, 575], [1.0, 1.0]],
            components=[dict(grid=[[0], [1.0]]), dict(grid=[[575], [1.0]])],
        )
        rows = [normal, small, large]
        refs = {"product": []}
        cal = {"cuts": {"product": {m: {"value": 0.5} for m in [*labels, "A_max"]}}}
        tables, private = defaultdict(list), []
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            blob = folder / "part.jsonl.gz"
            with gzip.open(blob, "wt") as f:
                for sample in rows:
                    for m in labels:
                        k = 576 if m == "D" else 192
                        order = list(range(k))
                        if m == "DY":
                            order[-1] = 575
                        value = float(m == "DY" and sample["gold"])
                        r = dict(
                            sample,
                            protocol="p",
                            phase="test",
                            image="image",
                            mapping={"visual_hash": "v"},
                            n=576,
                            k=k,
                            arm=m,
                            method=m,
                            lam=0.0,
                            raw="No.",
                            stop="eos",
                            bank_hash="b",
                            selected=order,
                            selection_order=order,
                            yes=value,
                            no=0.0,
                            s=value,
                            anomaly=[1.0] + [0.0] * 575,
                        )
                        print(json.dumps(r), file=f)
            receipt = dict(
                part=0,
                parts=1,
                protocol="p",
                sha256=hashfile(blob),
                dataset="VisA",
                phase="test",
                banks={"product": dict(bank_hash="b", references=[])},
                count=len(labels) * len(rows),
            )
            Path(str(blob) + ".done.json").write_text(json.dumps(receipt))
            with (
                patch.object(evaluate, "jobs", return_value=(refs, rows)),
                patch.object(evaluate, "identity", return_value="p"),
                patch.object(evaluate, "arms", return_value=labels),
                patch.object(diagnostics, "jobs", return_value=(refs, rows)),
            ):
                samples, scores, test = evaluate.read_shards(
                    "VisA", "test", folder, None
                )
                test.update(evaluate.summarize(samples, scores, cal["cuts"]))
                diagnostics.analyze("VisA", cal, test, folder, tables, private)
        self.assertEqual(len(private), 1)
        self.assertEqual(tables["cases"][0]["event"], "micro_DY_only")
        (x,) = [
            v
            for v in tables["coverage"]
            if v["arm"] == "ST" and v["group"] == "micro" and v["prefix"] == 192
        ]
        self.assertEqual(x["full_but_missed"], 1)
        self.assertEqual(len(tables["retention_pairs"]), 27)
        nonempty = [
            r for r in tables["retention_pairs"] if r["group"] == "micro" and r["n"]
        ]
        self.assertEqual(len(nonempty), 1)
        self.assertEqual(nonempty[0]["dy_coverage"], "all")
        self.assertEqual(nonempty[0]["st_coverage"], "all")
        self.assertEqual(nonempty[0]["left_only"], 1)
        self.assertEqual(nonempty[0]["missed_all_llm"], 0)
        (x,) = [
            v
            for v in tables["components"]
            if v["arm"] == "DY" and v["group"] == "positive"
        ]
        self.assertEqual(x["mean_half_component_share"], 1.0)
        (x,) = [
            v for v in tables["order"] if v["group"] == "all" and v["prefix"] == 192
        ]
        self.assertEqual(x["first_in_block"], 3)
        self.assertEqual(x["first_step_mean_if_changed_192"], 192.0)
        early = next(
            v for v in tables["order"] if v["group"] == "all" and v["prefix"] == 32
        )
        self.assertEqual(early["prefix_order_different"], 0)
        self.assertEqual(early["changed_n_192"], 3)

    def test_secondary_replays_bootstrap(self):
        methods = ("D", "V", "ST", "DY", "SP", "AN", "A_max")
        cal, test, ca, te = {}, {}, {}, {}
        for product in ("x", "y"):
            for i in range(40):
                key = f"cal-{product}-{i}"
                cal[key] = dict(category=product, group_id=key, gold=0)
                ca[key] = {m: float((i + j) % 40) for j, m in enumerate(methods)}
            for i in range(12):
                key = f"test-{product}-{i}"
                test[key] = dict(
                    category=product,
                    group_id=key,
                    gold=int(i >= 5),
                    micro=product == "x" and i >= 7,
                )
                te[key] = {m: float((3 * i + j) % 42) for j, m in enumerate(methods)}
        cuts = evaluate.calibrate(cal, ca)
        main = intervals.paired(cal, ca, test, te, cuts, reps=257)
        rows = paired_checks.estimates("fixture", cal, ca, test, te, main, reps=257)
        self.assertEqual(len(rows), 24)
        no_micro = next(
            r for r in rows if r["category"] == "y" and r["metric"] == "micro_recall"
        )
        self.assertEqual(no_micro["valid"], 0)
        self.assertIsNone(no_micro["difference"])
        static = next(r for r in rows if r["left"] == "ST" and r["metric"] == "recall")
        self.assertEqual(static["valid"], 257)

    def test_decision(self):
        test = {
            "metrics": {"DY": {"auroc": 0.78}, "V": {"auroc": 0.78}},
            "fpr_gate": {m: {"within_1pp": True} for m in ("V", "ST")},
        }
        d = {
            "same_weight_reference": "ST",
            "comparisons": {
                m: {
                    "micro_recall": {"difference": 0.1, "interval_95": [0.01, 0.2]},
                    "micro_at_05": {"difference": 0.05},
                    "fpr": {"interval_95": [-0.03, 0.03]},
                }
                for m in ("V", "ST", "SP")
            },
        }
        self.assertTrue(gates(test, d)["all_passed"])
        d["comparisons"]["ST"]["micro_recall"]["interval_95"][0] = 0.0
        self.assertFalse(gates(test, d)["all_passed"])
        d["comparisons"]["ST"]["micro_recall"]["interval_95"][0] = 0.01
        d["comparisons"]["SP"]["micro_recall"]["difference"] = 0.0
        self.assertFalse(gates(test, d)["all_passed"])
        d["comparisons"]["SP"]["micro_recall"]["difference"] = 0.05
        test["fpr_gate"]["V"]["within_1pp"] = False
        self.assertFalse(gates(test, d)["all_passed"])


if __name__ == "__main__":
    unittest.main()
