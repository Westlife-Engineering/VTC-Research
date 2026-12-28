"""Synthetic lock and scoring checks, without model, GPU or external data."""
import csv
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from lt.score import bootstrap, main, specific
from lt.score_io import FIELDS, NAMES, NONE, load_manifest, load_predictions


def view(i, state, pixels):
    menus = {k: list(NAMES[k]) for k in FIELDS}
    menus["binding"] = ["HS@upper-left", "HS@lower-left", "AK@upper-left", "AK@lower-left", NONE]
    truth = (["Yes", "HS", "upper-left", "HS@upper-left"] if state == "visible"
             else ["No", NONE, NONE, NONE])
    questions = {}
    for field, value in zip(FIELDS, truth):
        menu = menus[field]
        ids = dict(zip("ABCDEFGHI", menu))
        options = {k: NAMES[field][v] for k, v in ids.items()}
        prompt = "\n".join([field, *(f"{k}. {v}" for k, v in options.items()), "Choose one"])
        target = menu.index(value)
        questions[field] = dict(prompt=prompt, letters=list(ids), option_ids=ids, options=options,
                                answer=list(ids)[target], target=target, question_id=f"{i}:{field}",
                                semantic_answer=value)
    return dict(view_id=f"view{i}", group_id=f"group{i}", object_id=f"object{i}", image=f"img{i}",
                visibility=state, mask_pixels=pixels, category="toy", camera="C1",
                supports=["s.jpg", "t.jpg"], support_view_ids=["s", "t"], support_group_ids=["S", "T"],
                scope="per-camera", seed=42, questions=questions)


def predictions(rows, adapter="none", route="global", shot=1, kq=49):
    result = []
    for row in rows:
        for f, q in row["questions"].items():
            result.append(dict(adapter=adapter, route=route, group_id=row["group_id"], view_id=row["view_id"],
                               support_view_ids=row["support_view_ids"][:shot], field=f, target=q["target"],
                               question_id=q["question_id"], pred=q["answer"], kq=kq, kr=[16 // shot] * shot,
                               prompt_sha256=sha256(q["prompt"].encode()).hexdigest(),
                               logits=[int(letter == q["answer"]) for letter in q["letters"]]))
    return result


def write(path, records):
    path.write_text("".join(json.dumps(item) + "\n" for item in records))
    return path


def pick(table, **filters):
    (row,) = [r for r in table if all(r[k] == v for k, v in filters.items())]
    return row


class ScoreTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.rows = [view(0, "normal", 0), view(1, "invisible", 0),
                     view(2, "visible", 2621), view(3, "visible", 2622)]
        self.manifest = write(self.root / "manifest.jsonl", self.rows)
        self.pred = self.root / "pred.jsonl"

    def run_cli(self, *extra):
        out = self.root / "results"
        main(["--manifest", self.manifest.as_posix(), "--bootstrap", "64", "--out", out.as_posix(),
              "--pred", self.pred.as_posix(), *extra])
        tables = {}
        for path in out.glob("*.csv"):
            with path.open() as stream:
                tables[path.stem] = list(csv.DictReader(stream))
        return json.loads((out / "summary.json").read_text()), tables

    def test_modes_false_alarms_tiny_and_joint(self):
        records = predictions(self.rows)
        records[0]["pred"] = "A"
        records[4]["pred"] = " B"
        records[8]["pred"] = "B"
        records[9]["pred"] = "I"
        records[9]["logits"][-1] = 2
        records[11]["pred"] = "C"
        write(self.pred, records[::-1])
        meta, tables = self.run_cli()
        self.assertFalse(meta["arms"][0]["ordered"])
        self.assertEqual(meta["arms"][0]["total_mean"], 65)

        def value(subset, field, metric="accuracy", mode="first"):
            return float(pick(tables["arm"], subset=subset, field=field, metric=metric, mode=mode)["value"])

        self.assertEqual(value("normal", "vis", "alarm"), 1)
        self.assertEqual(value("invisible", "vis", "alarm"), 0)
        self.assertEqual(value("invisible", "vis", "invalid"), 1)
        self.assertEqual(value("invisible", "vis"), 0)
        self.assertEqual(value("tiny", "vis"), 0)
        self.assertEqual(value("visible", "vis"), .5)
        self.assertEqual(value("visible", "type", "accuracy", "constrained"), .5)
        self.assertEqual(value("visible", "type", "specific_top1", "constrained"), 1)
        self.assertEqual(value("visible", "type", "specific_rank", "constrained"), 1)
        self.assertEqual(value("all", "type_loc"), .75)
        self.assertEqual(value("all", "singles"), .25)
        self.assertEqual(value("all", "binding"), .75)
        self.assertEqual(value("all", "all_fields"), .25)

    def test_paired_bootstrap_interaction_and_transitions(self):
        a, b = predictions(self.rows), predictions(self.rows, route="local")
        c, d = predictions(self.rows, "A"), predictions(self.rows, "A", "local")
        a[9]["pred"] = "I"
        b[13]["pred"] = "A"
        b[9]["pred"] = "B"
        c[9]["pred"] = "A"
        c[13]["pred"] = "I"
        full = predictions(self.rows, route="full", kq=196)
        records = a + b + c + d + full
        write(self.pred, records[::2])
        path = write(self.root / "shard.jsonl", records[1::2])
        meta, tables = self.run_cli(str(path))
        self.assertEqual(meta["files"][2]["sha256"], sha256(path.read_bytes()).hexdigest())
        filters = dict(subset="visible", mode="first", field="type", route="local")
        row = pick(tables["paired"], **filters, metric="accuracy", adapter="none", axis="route")
        self.assertEqual((row["rescued"], row["lost"]), ("0", "1"))
        self.assertEqual(float(row["delta"]), -.5)
        self.assertEqual(row["same_budget"], "True")
        full_rows = [r for r in tables["paired"] if r["route"] == "full"]
        self.assertTrue(all(r["same_budget"] == "False" for r in full_rows))
        row = pick(tables["interaction"], **filters, metric="accuracy")
        self.assertEqual(row["flipped"], "True")
        self.assertEqual(float(row["interaction"]), 1.5)
        self.assertTrue(float(row["lo"]) <= 1.5 <= float(row["hi"]))
        row = pick(tables["transitions"], **filters, axis="route", adapter="A",
                   before="specific_wrong", after="specific_correct")
        self.assertEqual(row["count"], "1")

    def test_reject_damaged_predictions(self):
        _, qs, _ = load_manifest(self.manifest, FIELDS, [])
        records = predictions(self.rows)
        errors = dict(group_id="foo", view_id="foo", field="loc", target=0, prompt_sha256="bad",
                      support_view_ids=["t"], pred=None, kq=0, kr=[8, 8], question_id="missing",
                      logits=[float("inf"), 0])
        for field, bad in errors.items():
            with self.subTest(field=field), self.assertRaises(ValueError):
                write(self.pred, [dict(records[0], **{field: bad}), *records[1:]])
                load_predictions([self.pred], qs, [])
        for damaged in (records[1:], records + [records[0]]):
            with self.assertRaises(ValueError):
                load_predictions([write(self.pred, damaged)], qs, [])

    def test_manifest_integrity(self):
        for key, value in (("mask_pixels", 10), ("view_id", "view1"), ("group_id", "S"),
                           ("support_view_ids", ["q", "t"]), ("seed", 345)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                write(self.manifest, [dict(self.rows[0], **{key: value}), *self.rows[1:]])
                load_manifest(self.manifest, FIELDS, [])
        for key, value in (("prompt", "x"), ("semantic_answer", "Yes"),
                           ("target", 0), ("question_id", "1:vis"), ("answer", "A")):
            self.rows[0] = view(0, "normal", 0)
            self.rows[0]["questions"]["vis"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                load_manifest(write(self.manifest, self.rows), FIELDS, [])

    def test_selected_field_two_shot(self):
        write(self.pred, [r for r in predictions(self.rows, shot=2) if r["field"] == "vis"])
        meta, tables = self.run_cli("--shot", "2", "--fields", "vis")
        self.assertEqual(meta["panel"]["questions"], 4)
        self.assertEqual({r["field"] for r in tables["arm"]}, {"vis"})

    def test_missing_base_adapter(self):
        write(self.pred, predictions(self.rows))
        with self.assertRaisesRegex(ValueError, "missing base adapter"):
            self.run_cli("--base-adapter", "absent")

    def test_repeated_group_and_ties(self):
        obs = np.array([[1., 0.], [1., 0.], [0., 1.]])
        reps = bootstrap(obs, ["a", "a", "b"], 100, 1)
        self.assertEqual(set(reps[:, 0]), {0., 2/3, 1.})
        np.testing.assert_allclose(reps.sum(axis=1), 1)
        self.assertIsNone(bootstrap(obs, ["a"] * 3, 100, 1))
        q = self.rows[2]["questions"]["type"]
        self.assertEqual(specific(q, [0] * 9), dict(specific_top1=False, specific_rank=4.5))


if __name__ == "__main__":
    unittest.main()
