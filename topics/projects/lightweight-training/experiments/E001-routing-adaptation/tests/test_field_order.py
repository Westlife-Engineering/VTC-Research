"""CPU-only checks with paired menus and deliberately conflicting answers."""
from collections import defaultdict
from copy import deepcopy
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock
from hashlib import sha256
import unittest

import numpy as np

from lt.field_order import SHIFTS, collect, field_scores, positions, tables, validate_menus
from lt.score_io import NAMES, NONE

if __package__:
    from .test_score import pick, predictions, view
else:
    from test_score import pick, predictions, view


def rotated(row):
    other = deepcopy(row)
    for field, q in other["questions"].items():
        letters, ids = q["letters"], list(q["option_ids"].values())
        i = SHIFTS[field]
        menu = ids[i:]+ids[:i]
        opts = {l: NAMES[field][s] for l, s in zip(letters, menu)}
        target = menu.index(q["semantic_answer"])
        q.update(prompt="\n".join([field, *(f"{l}. {v}" for l, v in opts.items()), "Choose one"]),
                 target=target, answer=letters[target], option_ids=dict(zip(letters, menu)), options=opts,
                 parent_question_id=q["question_id"], prompt_question_id=q["question_id"],
                 question_id=q["question_id"]+"rev", order_shift=i)
    return other


class FieldOrderTest(unittest.TestCase):
    def setUp(self):
        self.rows = [view(0, "normal", 0), view(1, "invisible", 0),
                     view(2, "visible", 2621), view(3, "visible", 2622)]
        for r in self.rows:
            r.update(image_sha256=r["image"], support_sha256s=r["supports"])
        self.rev = list(reversed([rotated(r) for r in self.rows]))
        self.pred = {}
        for row in self.rows+self.rev:
            for p in predictions([row]):
                q = row["questions"][p["field"]]
                p["option_order"] = list(q["option_ids"].values())
                self.pred[p["question_id"]] = p

    def test_changed_letter_same_meaning(self):
        output = tables(self.rows, self.rev, {"map": self.pred}, None, 0, 0)
        for row in output["arm"]:
            if row["metric"].endswith("_ok"):
                self.assertEqual(row["value"], 1)
            if row["metric"] in ("semantic_flip", "specific_flip", "mean_tie", "any_invalid"):
                self.assertEqual(row["count"], 0)
            if row["metric"].startswith("specific_"):
                self.assertIn(row["subset"], ("visible", "tiny"))
        self.assertFalse(output["paired"])

    def test_six_answers_binding_and_paired_direction(self):
        other = deepcopy(self.pred)
        other["2:bindingrev"]["pred"] = " A"
        other["3:vis"]["pred"] = "B"
        result = tables(self.rows, self.rev, {"base": self.pred, "test": other}, "base", 256, 42)

        def arm(field, metric, subset="visible"):
            return pick(result["arm"], arm="test", subset=subset, field=field, metric=metric)["count"]

        self.assertEqual(arm("singles", "rescued"), 1)
        self.assertEqual(arm("singles", "both_ok", "tiny"), 1)
        self.assertEqual(arm("binding", "lost", "tiny"), 1)
        self.assertEqual(arm("binding", "any_invalid"), 1)
        self.assertEqual(arm("binding", "semantic_flip"), 0)
        self.assertEqual(arm("all_fields", "both_ok"), 0)
        row = pick(result["paired"], arm="test", subset="visible", field="all_fields", metric="both_ok")
        self.assertEqual([row[k] for k in ("rescued", "lost", "delta", "lo", "hi")], [0, 2, -1, -1, -1])
        row = pick(result["paired"], arm="test", subset="visible", field="vis", metric="semantic_flip")
        self.assertEqual((row["up"], row["down"], row["lost"]), (1, 0, None))

    def test_negative_top_and_recognition(self):
        p = self.pred["2:typerev"]
        i = p["option_order"].index(NONE)
        p["pred"], p["logits"][i] = "ABCDEFGHI"[i], 3
        result = tables(self.rows, self.rev, {"map": self.pred}, None, 0, 42)
        def count(metric, field="type"):
            return pick(result["arm"], subset="tiny", field=field, metric=metric)["count"]
        self.assertEqual([count(m) for m in ("semantic_flip", "both_ok", "specific_both")], [1, 0, 1])
        self.assertEqual([count(m) for m in ("original_alarm", "reverse_alarm", "mean_alarm")], [1, 0, 0])
        self.assertEqual([count(m, "singles") for m in ("mean_ok", "specific_mean")], [0, 1])

    def test_semantic_average_tie_independent_of_letter(self):
        a, b = self.pred["2:vis"], self.pred["2:visrev"]
        b["pred"], b["logits"] = "A", [1, 0]
        q = self.rows[2]["questions"]["vis"]
        stats = field_scores("vis", q, a, b)
        self.assertTrue(stats["mean_tie"] and stats["semantic_flip"])
        self.assertFalse(stats["mean_alarm"] or stats["mean_ok"])
        self.assertEqual(field_scores("vis", q, b, a)["mean_ok"], stats["mean_ok"])

    def test_missing_arm_and_question(self):
        with self.assertRaisesRegex(ValueError, "baseline"):
            tables(self.rows, self.rev, {"map": self.pred}, "other", 1, 2)
        del self.pred["3:bindingrev"]
        with self.assertRaisesRegex(ValueError, "missing arm"):
            tables(self.rows, self.rev, {"map": self.pred}, None, 1, 2)

    def test_changed_source_or_menu(self):
        for key in ("support_sha256s", "image_sha256"):
            rev = deepcopy(self.rev)
            rev[0][key] = "changed"
            with self.assertRaisesRegex(ValueError, "view drift"):
                validate_menus(self.rows, rev)
        for key in ("order_shift", "parent_question_id", "prompt"):
            rev = deepcopy(self.rev)
            rev[0]["questions"]["binding"][key] = "changed"
            with self.assertRaisesRegex(ValueError, "menu mismatch"):
                validate_menus(self.rows, rev)

    def test_mrope_uses_grid_width(self):
        slots = [{"idx": [1, 3]}, {"idx": [0]}]
        expected = np.array([[0,1,1,3,4,6], [0,1,2,3,4,6], [0,2,2,3,4,6]], dtype="<i8")
        self.assertEqual(positions([1, 3, 5], slots, 2), (sha256(expected.tobytes()).hexdigest(), 6))
        slots[0]["idx"] = [3, 3]
        with self.assertRaisesRegex(ValueError, "raster"):
            positions([1, 3, 5], slots, 2)

    def test_batch_lock_and_request_order(self):
        # Isolate the sequential checks added after control_score.run_predictions.
        row = self.rows[2]
        with TemporaryDirectory() as path, mock.patch("lt.field_order.run_predictions") as validated:
            d = Path(path)
            config = dict(adapter="x", routes=["wide"], fields=list(SHIFTS), side=448,
                          manifests=["dev1.jsonl"], start=0, stop=None, stride=1)
            protocol = dict(model_revision="m", dataset_revision="d", precision="p",
                            attention="a", side=448, template_sha256="t")
            validated.return_value = dict(protocol=protocol)
            locks = defaultdict(dict)
            locks["budget"]["x/wide"] = [1, 1]
            slots = [dict(idx=[0], sources=[[0]], feature_sha256="a"*64)]*2
            sig, length = positions([1, 3, 5], slots, 16)
            with gzip.open(d/"layouts.jsonl.gz", "wt") as stream:
                stream.write(json.dumps(dict(positions=[sig]*4, slots=slots, id=0, route="wide"))+"\n")
            tok = mock.Mock()
            tok.encode.return_value.ids = [1, 151655, 2, 151655, 3]
            tok.decode.side_effect = lambda ids, **kw: chr(ids[0])
            items = [dict(question_id=q["question_id"], adapter="x", route="wide", layout_id=0,
                          first_id=ord(q["answer"]), pred=q["answer"], length=length)
                     for q in row["questions"].values()]

            def run():
                (d/"config.json").write_text(json.dumps(config))
                (d/"pred.jsonl").write_text("".join(json.dumps(p)+"\n" for p in items))
                collect(d, {"dev1": [row]}, 1, tok, locks, defaultdict(dict), [])

            run()
            self.assertEqual(locks["shared"]["micro_eval"], 4)
            config["micro_eval"] = 1
            with self.assertRaisesRegex(ValueError, "mixed B1 and B4"):
                run()
            config["micro_eval"] = 4
            items.reverse()
            with self.assertRaisesRegex(ValueError, "request order"):
                run()
            items.reverse()
            items[2]["length"] += 1
            with self.assertRaisesRegex(ValueError, "position signature"):
                run()
