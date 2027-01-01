import csv
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import engine as e
from lt.score_io import NONE
import peak_audit as audit
import quality


T2 = audit.Group("k16.t2_wide_p5_peak", "k16.wide_ab")
T3 = audit.Group("k64.t3_wide_p5_peak", "k64.t3_wide_p0")
UL, UR, LL, LR = audit.QUADRANTS


def question(qid, options, target):
    letters = list("ABCDE"[:len(options)])
    index = options.index(target)
    return dict(question_id=qid, letters=letters, option_ids=dict(zip(letters, options)),
                target=index, answer=letters[index], semantic_answer=target, prompt=qid)


def synthetic_panel(*groups):
    """Use non-raster option order with a tie that favors lower-right after dropping NONE."""
    rows = []
    for i in range(192):
        state = "visible" if i < 96 else "normal" if i < 144 else "invisible"
        visible = state == "visible"
        loc = (UL if i % 2 == 0 else LR) if visible else NONE
        gid, vid = f"workpiece-{i}", f"view-{i}"
        questions = {
            "vis": question(gid + "-vis", ["No", "Yes"], "Yes" if visible else "No"),
            "type": question(gid + "-type", [NONE, "dent"], "dent" if visible else NONE),
            "loc": question(gid + "-loc", [LR, NONE, UL, LL, UR], loc),
        }
        rows.append(dict(group_id=gid, view_id=vid, category="product", visibility=state,
                         loc=loc, code="dent", mask_pixels=int(visible), questions=questions,
                         refs=[("unused", "A"), ("unused", "B")], support_view_ids=["A"]))
    panel = quality.Panel("dev1", 42, False, rows)
    for group in groups:
        design = group.design()
        k, stage, route = design["k"], design["stage"], design["route"]
        idx = list(range(k))
        coords = [[8] * k, [8 + i // 16 for i in idx], [8 + i % 16 for i in idx]]
        for rule, name in group.arms.items():
            p0 = rule == "p0"
            control = {} if rule in ("peak", "p0") else {"output_mode": rule}
            checkpoint = e.sha(group.peak if not p0 else group.p0)
            fit = dict(seed=42, weights=dict(step=384 if p0 and stage == "t2" else 96,
                                             path="/unused/step.pt", sha256=checkpoint,
                                             weights=checkpoint))
            if not p0:
                fit.update(head="p5", input_mode="peak")
            panel.specs[name] = dict(name=name, mode=route, which="AB", k=k, controls=control, model=fit)
            layouts = panel.layout[name] = {}
            predictions = panel.pred[name] = {}
            for i, row in enumerate(rows):
                gid, vid = row["group_id"], row["view_id"]
                adapted = e.sha(gid + ("independent" if p0 and stage == "t3" else "adapted"))
                final = adapted if rule in ("zero", "p0") else e.sha(adapted + rule)
                lid = f"{i}-{name}"
                strength = dict(peak=.05, zero=0., opposite=.0500002, random=.05, p0=None)[rule]
                layouts[gid] = dict(
                    arm=name, group_id=gid, view_id=vid, layout_id=lid, idx=idx,
                    llm_support_ids=["A"], router_support_ids=["A", "B"], shot=2, grid_coords=coords,
                    a_sha256=e.sha("A"), raw=e.sha(gid + "raw"), score_sha=e.sha(gid + "score"),
                    adapted=adapted, final=final, logits_sha256=e.sha(final + "logits"),
                    input_sha256=e.sha(final + "vis"), hint_rel=strength,
                )
                if not p0:
                    layouts[gid]["hint_direction"] = 0
                for field, q in row["questions"].items():
                    qid = q["question_id"]
                    if field == "loc":
                        logits = dict(peak=[0., 0., 3., -1., -1.], opposite=[4., 1., 0., -1., -1.],
                                      zero=[2., 3., 0., -1., -1.], p0=[2., 3., 0., -1., -1.],
                                      random=[3., 1., 3., -1., -1.])[rule]
                    else:
                        yes = row["visibility"] == "visible" and (field == "type" or rule != "opposite")
                        logits = [0., 1.] if yes else [1., 0.]
                    best = max(range(len(logits)), key=logits.__getitem__)
                    tokens = list(range(100, 100 + len(logits)))
                    illegal = field == "loc" and rule == "random"
                    predictions[qid] = dict(
                        question_id=qid, route=name, field=field, group_id=gid, view_id=vid,
                        layout_id=lid, support_view_ids=["A"], target=q["target"],
                        option_token_ids=tokens, option_order=list(q["option_ids"].values()),
                        prompt_sha256=e.sha(q["prompt"]), input_sha256=e.sha(final + field),
                        positions=e.sha(field + "positions"), spans=[[2, 18], [20, 20 + k]],
                        length=22 + k, logits=logits, pred="?" if illegal else q["letters"][best],
                        first_id=1 if illegal else tokens[best], kq=k, kr=[16], kextra=0, generated=1,
                    )
    return panel


class PeakAudit(unittest.TestCase):
    def test_same_weights_readout_and_gate_on_two_partial_budgets(self):
        panel = synthetic_panel(T2, T3)
        tables, cases, checks = audit.analyze(panel, [T2, T3])
        self.assertEqual(len(cases), 192)
        self.assertEqual(checks[T2.peak]["p0"]["adapted_matches_peak"], 192)
        self.assertEqual(checks[T3.peak]["p0"]["adapted_matches_peak"], 0)
        self.assertAlmostEqual(checks[T2.peak]["opposite"]["max_abs_hint_rel_delta_vs_peak"], 2e-7)

        wrong = {r["rule"]: r for r in tables["following"]
                 if r["peak_arm"] == T2.peak and r["cohort"] == "peak_wrong"}
        self.assertEqual(wrong["peak"]["n"], 48)
        self.assertEqual(wrong["peak"]["peak_raw"], 48)
        self.assertEqual(wrong["peak"]["raw_loc"], 0)
        self.assertEqual(wrong["opposite"]["opposite_raw"], 48)
        self.assertEqual(wrong["opposite"]["raw_loc"], 48)
        self.assertEqual(wrong["opposite"]["raw_joint"], 0)
        self.assertEqual(wrong["opposite"]["opposite_mean_margin"], 4.)
        self.assertEqual(wrong["random"]["raw_illegal"], 48)
        self.assertEqual(wrong["random"]["peak_tied_top"], 48)
        self.assertEqual(wrong["random"]["opposite_tied_top"], 48)
        self.assertEqual(wrong["random"]["opposite_without_none"], 48)
        self.assertEqual(wrong["random"]["peak_without_none"], 0)
        self.assertIsNone(wrong["random"]["written_semantic_cue"])

        moves = {r["metric"]: r for r in tables["transitions"] if r["peak_arm"] == T2.peak
                 and r["cohort"] == "peak_wrong" and (r["before_rule"], r["after_rule"]) == ("peak", "opposite")}
        self.assertEqual(moves["raw_loc"]["rescued"], 48)
        self.assertEqual(moves["raw_loc"]["to_focus"], 48)
        self.assertEqual(moves["raw_loc"]["peak_to_opposite"], 48)
        self.assertEqual(moves["raw_loc"]["rescued_gate_open"], 0)
        self.assertEqual(moves["raw_loc"]["to_focus_gate_open"], 0)
        self.assertEqual(moves["gate"]["lost"], 48)
        self.assertEqual(moves["raw_joint"]["rescued"], 0)
        joint = next(r for r in tables["transitions"] if r["peak_arm"] == T2.peak
                     and r["cohort"] == "peak_correct" and r["metric"] == "raw_joint"
                     and (r["before_rule"], r["after_rule"]) == ("peak", "opposite"))
        self.assertEqual(joint["lost_both"], 48)
        self.assertEqual(joint["lost_loc_only"] + joint["lost_gate_only"], 0)

    def test_rejects_control_and_evidence_drift(self):
        for mode, diagnostic in (("weights", "unmatched peak checkpoint"), ("norm", "unequal pre-rounding norm"),
                                 ("zero", "nonzero zero replay"), ("score", "score_sha drift"),
                                 ("input", "packed input mismatch"), ("coords", "grid coordinate drift")):
            with self.subTest(mode=mode):
                panel = synthetic_panel(T2)
                group = panel.rows[0]["group_id"]
                name = T2.arms["opposite"]
                item = panel.layout[name][group]
                if mode == "weights":
                    panel.specs[name]["model"]["weights"]["weights"] = e.sha("wrong")
                elif mode == "norm":
                    item["hint_rel"] = .04
                elif mode == "zero":
                    panel.layout[T2.arms["zero"]][group]["hint_rel"] = .01
                elif mode == "score":
                    item["score_sha"] = e.sha("different score")
                elif mode == "input":
                    qid = panel.rows[0]["questions"]["loc"]["question_id"]
                    panel.pred[name][qid]["input_sha256"] = panel.pred[T2.peak][qid]["input_sha256"]
                elif mode == "coords":
                    item["grid_coords"] = [[x + 1 for x in values] for values in item["grid_coords"]]
                with self.assertRaisesRegex(RuntimeError, diagnostic):
                    audit.analyze(panel, [T2])

    def test_cli_replays_explicit_arms_and_seals_external_cases(self):
        panel = synthetic_panel(T2)
        with tempfile.TemporaryDirectory() as temp, patch.object(audit.e, "ROOT", Path(temp)):
            root = Path(temp)
            attempts = root / "accepted"
            attempts.mkdir()
            config = attempts / "config.json"
            config.write_text(json.dumps({"spec": {"jobs": [{"module": "study", "split": "dev2"}]}}))
            out, cases = root / "aggregate", root / "cases.json.gz"
            command = [str(out), "--cases-out", str(cases), "--attempt", str(attempts),
                       "--pair", T2.peak, T2.p0]
            with patch.object(audit.quality, "collect", return_value=panel) as collect:
                with self.assertRaisesRegex(RuntimeError, "exclusively dev1"):
                    audit.main(command)
                collect.assert_not_called()
                config.write_text(json.dumps({"spec": {"jobs": [{"module": "study", "split": "dev1"}]}}))
                audit.main(command)
                collect.assert_called_once_with([attempts], set(T2.arms.values()))
            receipt = json.loads((out / "receipt.json").read_bytes())
            self.assertEqual(receipt["per_workpiece"]["sha256"], e.digest(cases))
            self.assertEqual(len(json.loads(gzip.decompress(cases.read_bytes()))), 96)
            for name, digest in receipt["outputs"].items():
                self.assertEqual(digest, e.digest(out / name))
            with (out / "alarms.csv").open(newline="") as stream:
                alarms = list(csv.DictReader(stream))
            self.assertEqual(len(alarms), 15)
            self.assertEqual(sum(int(r["alarms"]) for r in alarms if r["stratum"] == "normal"), 0)

    def test_incomplete_or_incompatible_groups_fail(self):
        panel = synthetic_panel(T2)
        incomplete = audit.Group("k16.t2_r2_p5_peak", "k16.r2_ab")
        with self.assertRaisesRegex(RuntimeError, "missing or duplicate"):
            audit.analyze(panel, [T2, incomplete])
        with self.assertRaisesRegex(RuntimeError, "requires the explicit baseline"):
            audit.Group(T2.peak, T3.p0).design()
