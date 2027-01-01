"""Synthetic CPU tests for the label-selected direction probe."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import direction_probe as dp
import publish_checks
import quality
from test_formal_stats import make_row, prediction


_NORMS = (0.021, 0.023, 0.027, 0.029)


def _digest(value):
    return sha256(value.encode()).hexdigest()


def _fixture(stages=("t4",), *, support=42, reorder=False):
    rows = []
    for state, n in dp._STRATA.items():
        for i in range(n):
            row = make_row(f"{state}-{i}", state, category=f"product-{i % 3}")
            loc = row["questions"]["loc"]
            options = dict(zip("ABCDE", (*dp._QUADRANTS, dp.NONE), strict=True))
            letters = list(options)
            if reorder:
                letters = letters[2:] + letters[:2]
            truth = dp._QUADRANTS[i % 4] if state == "visible" else dp.NONE
            letter = next(k for k, value in options.items() if value == truth)
            loc.update(option_ids=options, letters=letters, semantic_answer=truth,
                       answer=letter, target=letters.index(letter))
            row["loc"] = truth
            row["refs"] = [(None, row["support_view_ids"][0]), (None, "B-reference")]
            rows.append(row)
    panel = quality.Panel("dev1", support, reorder, rows)
    maps = {}
    scores = np.ones(256, dtype=np.float32)
    scores[0] = 3
    idx = list(range(16))
    model = dict(seed=42, head="p5", input_mode="peak", weights=dict(step=96))
    right_by_rule = {
        "zero": {1}, "centered": {0, 3}, "centered_lr": {1}, "centered_ud": {2},
        "centered_opposite": set(),
    }
    for stage in stages:
        stage_model = model if stage == "t1" else dict(model, adapter_from=dict(step=96 if stage == "t3" else 384),
                                                      recipient=f"{stage}_wide", composite=_digest(stage))
        for rule in dp._RULES:
            name = dp._arm(stage, rule)
            panel.specs[name] = dict(name=name, k=16, mode="wide", which="AB", model=stage_model,
                                     controls=dict(output_mode=rule))
            panel.pred[name] = {}
            panel.layout[name] = {}
            for index, row in enumerate(rows):
                gid = row["group_id"]
                i = int(gid.rsplit("-", 1)[1])
                visible = row["visibility"] == "visible"
                layout_id = f"{index}-{name}"
                adapted = _digest(f"{gid}-{stage}-adapted")
                final = adapted if rule == "zero" else _digest(f"{gid}-{name}-final")
                panel.layout[name][gid] = dict(
                    layout_id=layout_id, arm=name, group_id=gid, view_id=row["view_id"],
                    llm_support_ids=row["support_view_ids"], router_support_ids=[ref[1] for ref in row["refs"]],
                    shot=2, idx=idx, raw=_digest(gid), score_sha=_digest("scores"), a_sha256=_digest("A"),
                    grid_coords=[[1] * 16, [1] * 16, [j + 1 for j in idx]],
                    adapted=adapted, final=final, hint_direction=0, hint_rel=0 if rule == "zero" else _NORMS[0],
                    input_sha256=_digest(f"{final}-vis"), logits_sha256=_digest(f"{final}-logits"),
                )
                maps[name, gid] = scores
                for field in dp.e.SINGLES:
                    q = row["questions"][field]
                    if field == "vis":
                        # Other arms deliberately disagree with the gate on workpieces 0 and 1.
                        yes = visible and ((i != 1) if rule == "zero" else (i != 0))
                        logits = [0, 1] if yes else [1, 0]
                    elif field == "type":
                        logits = [3, 0, 1] if visible else [0, 0, 3]
                    else:
                        truth = row["loc"]
                        if not visible:
                            ls = {dp.NONE: 4}
                        elif i in right_by_rule[rule]:
                            ls = {truth: 4}
                        elif i == 2 or i > 3:
                            ls = {dp.NONE: 4, truth: 2}
                        else:
                            ls = {truth: 2, dp._QUADRANTS[(i + 1) % 4]: 4}
                        logits = [ls.get(q["option_ids"][c], 0) for c in q["letters"]]
                    pred = prediction(name, row, field, logits)
                    pred.update(layout_id=layout_id, input_sha256=_digest(f"{final}-{field}"),
                                length=45, spans=[[1, 17], [22, 38]], positions=_digest(f"{gid}-{field}-positions"))
                    panel.pred[name][q["question_id"]] = pred
    return panel, maps


class DirectionProbeTest(unittest.TestCase):
    def test_truth_chooses_the_xor_arm_and_keeps_zero_gate(self):
        panel, _ = _fixture()
        predictions = {rule: panel.pred[dp._arm("t4", rule)] for rule in dp._RULES}
        for i, expected in enumerate(dp._FLIPS):
            rows = panel.rows
            observed, gate, correct, selected = dp._visible_item(rows[i], predictions, 0)
            self.assertEqual(selected, expected)
            self.assertIs(observed[dp._TRUTH], observed[selected])
            self.assertEqual(gate, i != 1)
            self.assertEqual(correct, i == 0)
        observed, *_ = dp._visible_item(panel.rows[0], predictions, 0)
        self.assertTrue(observed["centered"].joint)
        self.assertEqual(observed["zero"].versus_other_quadrants, -2)
        self.assertEqual(observed["centered"].versus_other_quadrants, 4)
        self.assertEqual(observed["centered"].versus_none, 4)
        with self.assertRaisesRegex(RuntimeError, "requires a visible"):
            dp._visible_item(panel.rows[96], predictions, 0)

    def test_model_support_and_order_conditions(self):
        primary, _ = _fixture(("t1", "t4"))
        self.assertEqual(tuple(dp._validate_specs(primary, ("t1", "t4"))), ("t1", "t4"))
        primary.seed = 2027
        with self.assertRaisesRegex(RuntimeError, "only --stage t4"):
            dp._validate_specs(primary, ("t1", "t4"))
        alternate, _ = _fixture(support=2027)
        self.assertEqual(tuple(dp._validate_specs(alternate, ("t4",))), ("t4",))
        alternate.reorder = True
        with self.assertRaisesRegex(RuntimeError, "only --stage t4"):
            dp._validate_specs(alternate, ("t4",))
        alternate.seed = 42
        self.assertEqual(tuple(dp._validate_specs(alternate, ("t4",))), ("t4",))
        alternate.specs[dp._arm("t4", "centered_ud")]["controls"] = {"output_mode": "centered_lr"}
        with self.assertRaisesRegex(RuntimeError, "unmatched position control"):
            dp._validate_specs(alternate, ("t4",))

    def test_layout_pairing_checks_rms_peak_and_positions(self):
        panel, maps = _fixture()
        directions, layout = dp._verify_layouts(panel, ("t4",), maps, _NORMS)
        self.assertEqual(set(directions.values()), {0})
        self.assertEqual(layout["t4"]["workpieces"], 192)
        self.assertEqual(layout["t4"]["arms"]["zero"]["nonzero_writes"], 0)
        self.assertEqual(layout["t4"]["arms"]["centered_ud"]["max_abs_norm_error"], 0)
        other = dp._arm("t4", "centered_ud")
        panel.layout[other]["visible-0"]["hint_rel"] = 0.029
        with self.assertRaisesRegex(RuntimeError, "unexpected P5 hint RMS"):
            dp._verify_layouts(panel, ("t4",), maps, _NORMS)
        panel.layout[other]["visible-0"]["hint_rel"] = _NORMS[0]
        panel.layout[other]["visible-0"]["hint_direction"] = 1
        with self.assertRaisesRegex(RuntimeError, "original cue"):
            dp._verify_layouts(panel, ("t4",), maps, _NORMS)
        panel.layout[other]["visible-0"]["hint_direction"] = 0
        panel.pred[other]["visible-0-loc"]["positions"] = _digest("different positions")
        with self.assertRaisesRegex(RuntimeError, "packed coordinate drift"):
            dp._verify_layouts(panel, ("t4",), maps, _NORMS)

    def test_aggregate_keeps_fixed_and_truth_selected_contrasts(self):
        panel, _ = _fixture()
        directions = {row["group_id"]: 0 for row in panel.rows}
        counts, margins, choices = dp.analyze(panel, ("t4",), directions)
        self.assertEqual(choices["t4"], dict.fromkeys(dp._FLIPS, 24))
        index = {(row["scope"], row["comparison"], row["metric"]): row for row in counts}
        loc_peak = index["all_visible", "zero_to_peak", "loc"]
        self.assertEqual((loc_peak["n"], loc_peak["rescued"], loc_peak["lost"], loc_peak["net"]), (96, 2, 1, 1))
        self.assertEqual(loc_peak["selection"], "fixed")
        loc_truth = index["all_visible", "zero_to_truth_selected", "loc"]
        self.assertEqual((loc_truth["rescued"], loc_truth["lost"], loc_truth["net"]), (2, 0, 2))
        self.assertEqual(loc_truth["selection"], "label_selected_offline")
        joint = index["all_visible", "zero_to_truth_selected", "joint"]
        self.assertEqual((joint["gate_open"], joint["rescued"], joint["lost"]), (95, 2, 0))
        self.assertGreaterEqual(joint["rescued_ci_lo"], 0)
        self.assertEqual(joint["lost_ci_hi"], 0)
        self.assertEqual(index["peak_correct", "peak_to_truth_selected", "loc"]["net"], 0)
        self.assertEqual(index["peak_incorrect", "peak_to_truth_selected", "loc"]["lost"], 1)
        self.assertEqual({row["metric"] for row in margins}, {"versus_other_quadrants", "versus_none"})

    def test_empty_direction_stratum_has_no_interval(self):
        panel, _ = _fixture()
        directions = {row["group_id"]: dp._QUADRANTS.index(row["loc"])
                      for row in panel.rows if row["visibility"] == "visible"}
        counts, margins, _ = dp.analyze(panel, ("t4",), directions)
        empty = [row for row in counts + margins if row["scope"] == "peak_incorrect"]
        self.assertTrue(empty)
        self.assertTrue(all(row["n"] == 0 and row["ci_lo"] is None for row in empty))

    def test_low_quota_stops_before_collection(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            sentinel = root / ".ops-20270101" / "LOW"
            sentinel.parent.mkdir()
            sentinel.touch()
            with patch.object(dp.e, "ROOT", root), patch.object(dp.joint_factors, "_collect") as collect:
                with self.assertRaisesRegex(RuntimeError, "direction probe paused"):
                    dp.report(root / "out", [root / "unopened"], ("t4",), [])
                collect.assert_not_called()

    def test_dev2_is_rejected_before_sources_or_predictions(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            attempt = root / "runs" / "synthetic" / "attempt-01"
            attempt.mkdir(parents=True)
            config = dict(spec=dict(jobs=[dict(module="study", action="evaluate", split="dev2",
                                               support_seed=42, reorder=False)]))
            (attempt / "config.json").write_text(json.dumps(config))
            with patch.object(dp.e, "ROOT", root), patch.object(dp.quality, "collect") as collect, \
                    patch.object(dp.analysis_record, "check_sources") as seal:
                with self.assertRaisesRegex(RuntimeError, "outside the dev1 evaluation condition"):
                    dp.report(root / "out", [attempt], ("t4",), [])
                collect.assert_not_called()
                seal.assert_not_called()

    def test_synthetic_receipt_can_be_published(self):
        panel, maps = _fixture(reorder=True)
        with TemporaryDirectory() as temp:
            root = Path(temp)
            attempt = root / "runs" / "synthetic" / "attempt-01"
            source = attempt / "src"
            source.mkdir(parents=True)
            hashes = {}
            for filename in ("position_extra.py", "study.py", "inference.py"):
                path = source / filename
                path.write_text(f"# synthetic {filename}")
                hashes[filename] = dp.e.digest(path)
            (attempt / "source.json").write_text(json.dumps(hashes))
            panel.sources = [dict(path=str(attempt / "worker-0"), arms=sorted(dp._names(("t4",))))]
            with patch.object(dp.e, "ROOT", root), \
                    patch.object(dp.joint_factors, "_collect", return_value=(panel, dict(training_seed=42))), \
                    patch.object(dp, "_verify_models", return_value=dict(centered=_NORMS)), \
                    patch.object(dp.direction_signal, "gpu_maps", return_value=maps):
                dp.report(root / "out", [attempt], ("t4",), [])
            publish_checks.export(root / "out", root / "published",
                                  pairs=[(dp._arm("t4", "zero"), dp._arm("t4", "centered_lr"))])
            pub = json.loads((root / "published" / "source.json").read_text())
            self.assertEqual(set(pub["outputs"]), {"direction-probe.csv", "direction-margins.csv"})
            self.assertEqual(pub["parents"], [[str(attempt)]])
            self.assertTrue(pub["settings"]["reorder"])
