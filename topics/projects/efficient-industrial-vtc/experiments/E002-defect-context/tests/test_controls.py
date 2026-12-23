from collections import Counter
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image

from diagnostics import controls, controlscore, review
from diagnostics.questions import NONE, make_controls, make_questions, model_request
from ivt.spec import ROOT, digest, put, sha
from real_eval.stimuli import Stimulus


class FixturePanel:
    sealed = True
    sha = "c" * 64

    def __init__(self):
        self.images = {
            "defect": dict(view_id="defect", group_id="defect-piece", native_image="native/d.jpg", category="toy",
                           camera="C1", visibility="visible", area_bin="tiny", mask_pixels=2, height=1024, width=1024),
            "normal": dict(view_id="normal", group_id="normal-piece", native_image="native/n.jpg", category="toy",
                           camera="C1", visibility="normal", area_bin=None, mask_pixels=None, height=1024, width=1024),
        }
        native = {v: r["native_image"] for v, r in self.images.items()}
        questions = make_questions({"defect": {"binary": "Yes", "location": "upper-left"},
                                    "normal": {"binary": "No", "type": NONE, "location": NONE}}, set(), seed=review.SEED)
        self.questions = {r["question_id"]: Stimulus(**model_request(r, native[r["view_id"]])) for r in questions}
        control_rows, gaps = make_controls(questions, {"defect": "normal", "normal": "defect"}, native, seed=review.SEED)
        self.data = dict(questions=questions, design_images=list(self.images.values()), controls=control_rows,
                         control_gaps=gaps, control_requests=[model_request(r, r["native_image"]) for r in control_rows],
                         design_pairs=[dict(pair_id="pair", visible_view_id="defect", normal_view_id="normal",
                                            visible_group_id="defect-piece", normal_group_id="normal-piece", category="toy",
                                            camera="C1", visible_area_bin="tiny")])
        self.lock = dict(control_counts=dict(Counter(r["variant"] + ":" + r["kind"] for r in control_rows)),
                         control_gaps=dict(Counter(f"{r['variant']}:{r['kind']}:{r['reason']}" for r in gaps)),
                         files={"control_requests.jsonl": "d" * 64})

    def rows(self, key):
        return self.data[key]

    def mate(self, view):
        return self.images["normal" if view == "defect" else "defect"]

    def selected(self, scope, index, total):
        assert (scope, index, total) == ("all", 0, 1)
        return list(self.images)

    def load(self, view):
        return Image.new("RGB", (1024, 1024), (0, 0, 0) if view == "normal" else (1, 1, 1))


class FixtureHost:
    @staticmethod
    def prepare(image, text, *, edge, check):
        assert edge == 672 and check
        return SimpleNamespace(ref_n=0, prompt=text, rgb=image.getpixel((0, 0)))

    @staticmethod
    def options(prompt, labels):
        return [9454, 2753] if labels == ("Yes", "No") else list(range(11, 11 + len(labels)))

    @staticmethod
    def answer(prompt, keep, projection, *, limit, check):
        assert keep is None and projection == "last" and check

    @staticmethod
    def result(prompt, keep, generated, option_ids, *, detail):
        n = 576 if prompt.rgb is not None else 0
        binary = option_ids == [9454, 2753]
        text = "Yes." if binary and prompt.rgb == (1, 1, 1) else "No." if binary else "A"
        first_id = option_ids[1] if text == "No." else option_ids[0]
        fields = dict(generated_ids=[first_id, 151645], raw_response=text, first_id=first_id,
                      nt=2, stop="eos", n=n, k=n, reference_n=0, text_n=15, length=n+15,
                      grid=[[1, 48, 48]] if n else [], visual_hash=digest(prompt.rgb), input_hash=digest(prompt.prompt),
                      position_hash=digest(n), pre_position_hash=digest(n), first_hash=digest(text),
                      selected=None, selected_sha=None, option_ids=option_ids, option_logits=list(range(len(option_ids))))
        if binary:
            fields.update(yes=-2., no=-1., s=-1.)
        return fields


class ControlTests(unittest.TestCase):
    def setUp(self):
        sandbox = TemporaryDirectory()
        self.addCleanup(sandbox.cleanup)
        self.root = Path(sandbox.name)
        self.panel = FixturePanel()

    def test_execution_receipt_and_paired_scores_on_all_automatic_kinds(self):
        panel = self.panel
        names = panel.selected("all", 0, 1)
        by_view = controls.requests(panel)
        questions, gold = controlscore.scoring_roster(panel, by_view)
        run = self.root / "20261220T162628Z-gpu41-ae9af2d4bc4e415ab88632dee24d2929"
        output = run / "output"
        output.mkdir(parents=True)
        prelock, calibration = "a" * 64, "b" * 64
        spec = dict(selectors=["uniform"])
        lock = controls.protocol(panel, spec, names, 0, 1, prelock, calibration, -.5, 0.)
        raw = output / "answers.jsonl.gz"
        host = FixtureHost()
        with patch.object(controls, "text_only", lambda host, prompt: SimpleNamespace(ref_n=0, prompt=prompt, rgb=None)):
            count = controls.execute(host, panel, names, by_view, raw)
        self.assertEqual(count, 12)
        self.assertEqual(len(gold), count)
        put(output / "protocol.json", lock)
        put(output / "summary.json", dict(protocol_sha256=sha(output / "protocol.json"),
                                          outputs_sha256=sha(raw), requests=count))
        source_file = Path(controls.__file__).resolve().relative_to(ROOT)
        source_copy = run / "source" / source_file
        source_copy.parent.mkdir(parents=True)
        copyfile(controls.__file__, source_copy)
        manifest = {str(source_file): sha(source_copy)}
        put(run / "snapshot.json", manifest)
        put(run / "request.json", dict(run_id=run.name, experiment="E002", module=controls.MODULE,
                                       git="e" * 40, source=digest(manifest)))
        files = {str(p.relative_to(run)): [p.stat().st_size, sha(p)] for p in run.rglob("*") if p.is_file()}
        put(run / "exit.json", dict(run_id=run.name, rc=0, conflict=False, files=files))
        predictions, proof = controlscore.load_control_run(run, panel, spec, by_view, prelock, calibration, -.5, 0.)
        self.assertEqual(proof["requests"], count)
        original = {}
        for qid, question in questions.items():
            stim = panel.questions[qid]
            with panel.load(question.view) as rgb:
                p = host.prepare(rgb, stim.prompt, edge=672, check=True)
            original[qid] = dict(**controls.generate(host, p, stim, None, "last"), kind=stim.kind)
        controlscore.verify_inputs(questions, original, predictions)
        tables, _ = controlscore.control_tables(questions, gold, original, predictions, -.5)
        self.assertEqual({row["kind"] for row in tables}, {"binary", "type", "location"})
        move = {(row["rule"], row["variant"]): row for row in tables
                if row["kind"] == "binary" and row["slice"] == "all"}
        self.assertEqual(move["generated", "swapped-image"]["original_invalid"], 2)
        self.assertEqual(move["period", "swapped-image"]["after"], 2)
        self.assertEqual(move["period", "swapped-image"]["control_follows_original"], 0)
        self.assertEqual(move["period", "text-only"]["after"], 1)
        self.assertEqual(move["common", "swapped-image"]["after"], 1)
        raw.write_bytes(raw.read_bytes() + b"tampered")
        with self.assertRaises(AssertionError):
            controlscore.load_control_run(run, panel, spec, by_view, prelock, calibration, -.5, 0.)

    def test_inference_rejects_injected_truth_and_swaps_outside_the_frozen_pair(self):
        rows = self.panel.data["control_requests"]
        index = next(i for i, row in enumerate(rows) if row["variant"] == "swapped-image")
        row = rows[index]
        rows[index] = row | {"answer": "Yes"}
        with self.assertRaisesRegex(ValueError, "Invalid fields"):
            controls.requests(self.panel)
        rows[index] = row | {"native_image": self.panel.questions[row["question_id"]].native_image}
        with self.assertRaisesRegex(ValueError, "locked mate"):
            controls.requests(self.panel)

    def test_prelock_must_be_independently_supplied_before_loading_panel(self):
        record = self.root / "prelock.json"
        record.write_bytes(b"prefrozen fixture\n")
        with patch.object(controls, "Panel") as panel:
            with self.assertRaisesRegex(ValueError, "Frozen file changed"):
                controls.review_inputs(self.root, self.panel.sha, "0" * 64, "b" * 64)
            panel.assert_not_called()


if __name__ == "__main__":
    unittest.main()
