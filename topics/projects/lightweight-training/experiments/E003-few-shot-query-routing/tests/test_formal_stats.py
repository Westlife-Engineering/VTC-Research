from copy import deepcopy
from hashlib import sha256
import json
import unittest

from lt.score_io import NONE

from formal_stats import score


_FIELDS = ("vis", "type", "loc")
_OPTIONS = {
    "vis": {"A": "No", "B": "Yes"},
    "type": {"A": "AK", "B": "BX", "C": NONE},
    "loc": {"A": "upper-left", "B": "lower-right", "C": NONE},
}


def make_row(gid, state, category="product-a", pixels=1200, camera="C1"):
    visible = state == "visible"
    truth = {"vis": "Yes" if visible else "No", "type": "AK" if visible else NONE,
             "loc": "upper-left" if visible else NONE}
    questions = {}
    for field in _FIELDS:
        options = _OPTIONS[field].copy()
        letters = list(options)
        answer = next(key for key, value in options.items() if value == truth[field])
        questions[field] = dict(
            question_id=f"{gid}-{field}", letters=letters, option_ids=options,
            target=letters.index(answer), answer=answer, semantic_answer=truth[field],
            prompt=f"Inspection {gid} {field}",
        )
    return dict(group_id=gid, view_id=f"{gid}-{camera}", category=category, camera=camera,
                support_view_ids=[f"{category}-normal-reference-{camera}"],
                visibility=state, mask_pixels=pixels if visible else 0,
                code=truth["type"], loc=truth["loc"], questions=questions)


def prediction(arm, row, field, logits, pred=None):
    q = row["questions"][field]
    mapping = q["option_ids"]
    letters = q["letters"]
    if pred is None:
        pred = letters[max(range(len(logits)), key=logits.__getitem__)]
    option_ids = list(range(200, 200 + len(letters)))
    return dict(
        question_id=q["question_id"], route=arm, group_id=row["group_id"],
        view_id=row["view_id"], support_view_ids=row["support_view_ids"], field=field,
        pred=pred, first_id=option_ids[letters.index(pred)] if pred in letters else 99,
        target=q["target"], option_order=[mapping[letter] for letter in letters],
        prompt_sha256=sha256(q["prompt"].encode()).hexdigest(), option_token_ids=option_ids,
        kq=16, kr=[16], kextra=0, generated=1, logits=logits,
    )


def adaptive_predictions(arm, rows, margins=None, correct=None, invalid=False):
    predictions = {}
    margins = margins or {}
    for row in rows:
        gid = row["group_id"]
        visible = row["visibility"] == "visible"
        success = correct is None or gid in correct
        margin = margins.get(gid, 2 if visible and success else -1)
        for field in _FIELDS:
            if field == "vis":
                logits = [0, margin]
            else:
                logits = [2, 0, 1] if visible and success else [1, 0, 2]
            record = prediction(arm, row, field, logits, pred="INVALID" if invalid else None)
            predictions[record["question_id"]] = record
    return predictions


class FormalStatsTests(unittest.TestCase):
    def test_reused_cluster_draws_equal_e001_bootstrap(self):
        from lt.score import bootstrap
        from formal_stats import _resampled_delta
        import numpy as np
        rng=np.random.default_rng(112)
        for n in (3,13,48,96,192):
            for reps in (0,19,128,2000):
                groups=rng.integers(0,24,n)
                values=rng.integers(-1,2,n)
                expected=bootstrap(values[:,None],groups,reps,42)
                actual=_resampled_delta(values,groups,reps)
                if expected is None:
                    self.assertIsNone(actual)
                else:
                    np.testing.assert_array_equal(expected[:,0],actual)


    def test_strict_rank_threshold_keeps_ties_together_and_replays(self):
        rows = [make_row("visible", "visible"), make_row("invisible", "invisible")]
        rows += [make_row(f"normal{i}", "normal", category=f"p{i % 3}") for i in range(48)]
        margins = {f"normal{i}": value for i, value in enumerate([10, 9, 8, 7, 7])}
        margins.update(visible=8, invisible=9)
        arm = adaptive_predictions("wand", rows, margins)
        fitted = score(rows, {"wand": arm}, [], draws=0)
        cut = fitted["thresholds"]["wand"]
        self.assertEqual(cut["value"], 7)
        self.assertEqual(cut["max_calibration_alarms"], 4)
        self.assertEqual(cut["calibration_alarms"], 3)
        self.assertEqual(cut["boundary_ties"], 2)
        self.assertEqual(cut["operator"], ">")
        metrics = fitted["arms"]["wand"]["overall"]
        self.assertEqual(metrics["threshold_normal_fpr"], dict(numerator=3, n=48, rate=3/48))
        self.assertEqual(metrics["threshold_invisible_fpr"]["numerator"], 1)
        self.assertEqual(metrics["threshold_visible_recall"]["numerator"], 1)
        self.assertAlmostEqual(metrics["visible_vs_normal_auroc"]["value"], 45.5 / 48)
        self.assertEqual(metrics["visible_vs_normal_auroc"]["n_normal"], 48)

        reverse = dict(margins, normal0=7, normal1=7, normal2=7, invisible=7, visible=7)
        dev2 = score(rows, {"wand": adaptive_predictions("wand", rows, reverse)}, [],
                     draws=0, thresholds=fitted["thresholds"])
        with self.assertRaises(ValueError):
            score(rows, {"wand": arm}, [], draws=0, thresholds={"wand": None})
        self.assertEqual(dev2["thresholds"], fitted["thresholds"])
        self.assertEqual(dev2["threshold_source"], "locked_dev1")
        replay = dev2["arms"]["wand"]["overall"]
        for key in ("threshold_normal_fpr", "threshold_invisible_fpr", "threshold_visible_recall"):
            self.assertEqual(replay[key]["numerator"], 0)

    def test_illegal_first_tokens_are_counted_but_never_filtered_from_no_none(self):
        rows = [make_row("v1", "visible"), make_row("v2", "visible"),
                make_row("n", "normal"), make_row("i", "invisible")]
        preds = adaptive_predictions("all-invalid", rows, invalid=True)
        preds["v1-type"]["logits"] = [1.0, 1.0, 5.0]
        preds["v1-loc"]["logits"] = [1.0, 1.0, 5.0]
        preds["v2-type"]["logits"] = [0.0, 1.0, 5.0]
        report = score(rows, {"all-invalid": preds}, [], draws=0)
        metrics = report["arms"]["all-invalid"]["overall"]
        self.assertEqual(metrics["invalid_answers"], dict(numerator=12, n=12, rate=1.0))
        self.assertEqual(metrics["invalid_any"], dict(numerator=4, n=4, rate=1.0))
        self.assertEqual(metrics["visible_joint"], dict(numerator=0, n=2, rate=0.0))
        self.assertEqual(metrics["visible_type"], dict(numerator=0, n=2, rate=0.0))
        self.assertEqual(metrics["visible_loc_without_none"], dict(numerator=2, n=2, rate=1.0))
        self.assertEqual(metrics["visible_type_without_none"], dict(numerator=1, n=2, rate=0.5))
        self.assertEqual(metrics["normal_fpr"]["numerator"], 0)
        self.assertEqual(metrics["threshold_visible_recall"]["numerator"], 2)
        json.dumps(report, allow_nan=False)

    def test_paired_product_bootstrap_and_disjoint_transition_denominators(self):
        rows = [make_row(f"v{i}", "visible", f"product-{i // 2}", pixels=2621 + i, camera=f"C{i % 2 + 1}")
                for i in range(4)]
        rows.append(make_row("n", "normal"))
        groups = [r["group_id"] for r in rows]
        arms = {
            "base": adaptive_predictions("base", rows, correct={"v0", "v1"}),
            "other": adaptive_predictions("other", rows, correct={"v1", "v2", "v3"}),
        }
        selections = {arm: {gid: list(range(16)) for gid in groups} for arm in arms}
        for gid in ("v0", "v2"):
            selections["other"][gid] = list(range(1, 17))
        result = score(rows, arms, [("base", "other")], selections=selections)
        repeat = score(rows, arms, [("base", "other")], selections=selections)
        self.assertEqual(result, repeat)
        record = result["contrasts"][0]
        joint = record["overall"]["visible_joint"]
        self.assertEqual(joint["n"], 4)
        self.assertEqual(joint["products"], 2)
        self.assertEqual(joint["rescued"], 2)
        self.assertEqual(joint["lost"], 1)
        self.assertEqual(joint["retained"], 1)
        self.assertEqual(joint["rescue_denominator"], 2)
        self.assertEqual(joint["loss_denominator"], 2)
        self.assertEqual(joint["retention_rate"], 0.5)
        self.assertEqual(joint["delta"], 0.25)
        self.assertEqual(joint["ci95"], dict(lo=-0.5, hi=1.0))
        self.assertEqual(joint["increased_group_ids"], ["v2", "v3"])
        self.assertEqual(joint["decreased_group_ids"], ["v0"])
        self.assertEqual(record["by_mask_size"]["tiny"]["visible_joint"]["n"], 1)
        self.assertEqual(record["by_mask_size"]["larger_visible"]["visible_joint"]["n"], 3)
        self.assertIsNone(record["by_product"]["product-0"]["visible_joint"]["ci95"]["lo"])
        self.assertEqual(record["by_camera"]["C2"]["visible_joint"]["n"], 2)
        self.assertEqual(record["by_selection"]["status"], "available")
        self.assertEqual(record["by_selection"]["changed"], 2)
        self.assertEqual(record["by_selection"]["scopes"]["unchanged"]["visible_joint"]["n"], 2)
        auroc = record["overall"]["visible_vs_normal_auroc"]
        self.assertGreater(auroc["valid_draws"], 0)
        self.assertLess(auroc["valid_draws"], 2000)
        transitions = record["semantic_transitions"]["by_visibility"]["visible"]
        self.assertEqual(transitions["n"], 4)
        self.assertIn(dict(before="negative", after="specific_correct", n=2), transitions["fields"]["loc"])

    def test_rejects_missing_extra_or_misaligned_evidence(self):
        rows = [make_row("v", "visible"), make_row("n", "normal")]
        predictions = adaptive_predictions("arm", rows)
        for key, value in (
            ("question_id", "n-type"), ("target", 1), ("field", "loc"),
            ("option_order", ["BX", "AK", NONE]), ("first_id", 999),
            ("prompt_sha256", "broken"), ("support_view_ids", ["wrong-normal"]),
            ("view_id", "wrong-view"), ("logits", [3.0, 1.0, float("nan")]),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                bad = deepcopy(predictions)
                bad["v-type"][key] = value
                score(rows, {"arm": bad}, [], draws=0)
        for bad in (dict(list(predictions.items())[1:]), predictions | {"x": predictions["v-type"]}):
            with self.assertRaises(ValueError):
                score(rows, {"arm": bad}, [], draws=0)
        with self.assertRaises(ValueError):
            score(rows + [rows[0]], {"arm": predictions}, [], draws=0)

    def test_score_is_keyed_by_question_identity_and_preserves_missing_selection_status(self):
        rows = [make_row("n", "normal"), make_row("v", "visible")]
        arms = {name: adaptive_predictions(name, rows) for name in ("A", "B")}
        inverse_order = {name: dict(reversed(list(p.items()))) for name, p in arms.items()}
        first = score(rows, arms, [("A", "B")], draws=0)
        second = score(rows, inverse_order, [("A", "B")], draws=0)
        self.assertEqual(first, second)
        self.assertEqual(first["contrasts"][0]["by_selection"], dict(status="missing", scopes={}))
        with self.assertRaises(ValueError):
            score(rows, arms, [("A", "B")], draws=0, selections={"A": {"n": list(range(16))}})
