"""DScale9r 只用合成行和模拟回执，不读取实际评分或训练清单。"""
from contextlib import ExitStack
from unittest.mock import patch
import unittest

import numpy as np

from lt import balance_ranking as br


def fixture(draws=80):
    rows = [dict(group_id=i, object_id=i, view_id=i, category=i % 24,
                 visibility=("normal", "visible", "invisible", "visible")[(i//24) % 4])
            for i in range(576)]
    products = np.array([r["category"] for r in rows])
    states = np.array([r["visibility"] for r in rows])
    z = (states == "visible").astype(float)
    data = {("m512", "matched", 672):dict(vis_score=z),
            ("m512", "random", 672):dict(vis_score=z + 3*(products < 12)),
            ("t320", "matched", 672):dict(vis_score=(states == "invisible") - (states == "normal").astype(float)),
            ("t320", "random", 672):dict(vis_score=np.zeros(576))}
    return data, rows, br.fc.product_matrix(products, draws)


def find(effects, arch, group, scope):
    row, = (r for r in effects if (r["arch"], r["negatives"], r["scope"]) == (arch, group, scope))
    return row


class TestBalanceRanking(unittest.TestCase):
    def test_plan_and_code(self):
        br.prereg()
        with patch.object(br, "PLAN", "altered"):
            with self.assertRaisesRegex(ValueError, "plan"):
                br.prereg()

    def test_relative_gap_and_cancellation(self):
        data, rows, weights = fixture()
        data["m512", "matched", 576] = dict(vis_score=np.full(576, np.nan))
        obs, effects = br.analyze(data, rows, weights)
        self.assertEqual((len(obs), len(effects)), (36, 36))
        self.assertEqual({r["step"] for r in obs+effects}, {672})
        gap = find(effects, "m512", "both", "across_minus_within")
        self.assertEqual(gap["matched"], 0)
        self.assertAlmostEqual(gap["random"], -144/552)
        self.assertAlmostEqual(gap["delta"], 144/552)
        self.assertGreater(gap["delta_lo"], 0)
        self.assertAlmostEqual(find(effects, "m512", "both", "all")["delta"], .25)
        for scope in ("within", "across", "all"):
            for g, expected in (("normal", .5), ("invisible", -.5), ("both", 0)):
                self.assertEqual(find(effects, "t320", g, scope)["delta"], expected)
        with self.assertRaisesRegex(ValueError, "paired product"):
            br.analyze(data, rows, weights[:, ::-1])

    def test_paired_parent_bounds(self):
        data, rows, weights = fixture(2000)
        _, effects = br.analyze(data, rows, weights)
        comparisons = []
        for a in br.bc.NETS:
            x, y = [br.bc.auc_draws(rows, data[a, m, 672]["vis_score"], weights) for m in br.bc.MODES]
            lo, hi = br.fc.ci((x-y)[1:])
            comparisons.append(dict(arch=a, policy="672", contrast="matched_minus_random",
                                    metric="auroc", subset="all", before=y[0], after=x[0],
                                    delta=x[0]-y[0], lo=lo, hi=hi, n=576, draws=2000))
        br.verify_comparisons(effects, comparisons)
        comparisons[1]["hi"] += .1
        with self.assertRaisesRegex(ValueError, "frozen AUROC"):
            br.verify_comparisons(effects, comparisons)

    def test_prefix_exposure(self):
        rows = [dict(group_id=i, visibility=s) for i, s in enumerate(
            ["visible", "visible", "normal", "invisible"])]
        counts = br.mix(rows, {0, 1})
        self.assertEqual((counts["all_rate"], counts["old_rate"], counts["new_rate"],
                          counts["old_minus_new"]), (.5, 1, 0, 1))
        self.assertIsNone(br.mix(rows, set())["old_rate"])
        self.assertIsNone(br.mix(rows, set(range(4)))["old_minus_new"])

    def test_training_windows(self):
        products = set(range(24))
        arms = {}
        for m, p in zip(br.bc.MODES, br.bf.PANELS):
            arms[p] = [dict(group_id=i, category=i % 24,
                            visibility="visible" if i//24 % 32 < (16 if m=="matched" else 12) else "normal")
                       for i in range(2304)]
        arms[br.bf.PREFIX] = [dict(group_id=i, category=i % 24) for i in range(622)]
        proof = dict(new_objects=1682, shared_objects=622, common_replays=275)
        with patch.object(br.bc.PROBE, "prereg", return_value=dict.fromkeys(br.bf.PANELS)), \
             patch.object(br.bf.sf, "manifest", lambda path, h, n:arms[path.stem]), \
             patch.object(br.bf, "sources", return_value=([], {})), \
             patch.object(br.bf, "paired", return_value=proof):
            out = br.composition(products)
            self.assertEqual(len(out), 192)
            self.assertEqual({r["all_rate"] for r in out if r["mode"] == "random"}, {.375})
            self.assertEqual(sum(r["old_n"] for r in out if r["mode"]=="matched" and r["all_n"]==96), 622)
            proof["common_replays"] = 10
            with self.assertRaisesRegex(ValueError, "training panels"):
                br.composition(products)

    def test_recheck_identity(self):
        choice = br.ROOT/"scores/mock-select/balance_choices.json"
        parent = br.ROOT/"scores/mock-recheck"
        report = dict(stage="recheck", seed=20261228, draws=2000, outputs=dict.fromkeys(br.OUTPUTS, "sha"),
                      choice="sha", version=br.bc.PROBE.VERSION, modules=br.bc.modules(), a6="initial")
        receipt = dict(a6_choices="initial", branches="sha", a6="control",
                       selected_weights=[["m512", "matched", 672, "model"]])
        source = dict(arch="m512", mode="matched", step=672, checkpoint_sha256="model")
        parsed = ({("m512", "matched", 672):{}}, [source], None, None)
        with ExitStack() as stack:
            stack.enter_context(patch.object(br, "digest", return_value="sha"))
            stack.enter_context(patch.object(br.bc, "read", lambda p:report if p.name=="summary.json" else {}))
            for name, value in (("audit_receipt", receipt), ("locked_a6", {}), ("branches", ({}, {}, [])),
                                ("collect", parsed), ("cohort", ([], []))):
                stack.enter_context(patch.object(br.bc, name, return_value=value))
            br.verify_parent(choice, parent, "sha")
            with self.assertRaisesRegex(ValueError, "path or digest"):
                br.verify_parent(choice, parent, "wrong")
            with patch.dict(report, stage="select"):
                with self.assertRaisesRegex(ValueError, "proof"):
                    br.verify_parent(choice, parent, "sha")
            with patch.dict(receipt, branches="different"):
                with self.assertRaisesRegex(ValueError, "mismatch"):
                    br.verify_parent(choice, parent, "sha")
            source["checkpoint_sha256"] = "wrong"
            with self.assertRaisesRegex(ValueError, "weights"):
                br.verify_parent(choice, parent, "sha")
