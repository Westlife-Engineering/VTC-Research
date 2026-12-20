import copy
import gzip
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image
import torch

from ivt.model import tensor_hash
from diagnostics import epoch_io, epoch_probe as probe
from diagnostics.host_records import HostRecord, freeze_request


class FixtureHost:
    def prepare(self, image, text, *, edge, check):
        assert image.mode == "RGB" and edge == 672 and check
        n = probe.GRID.n
        inputs = torch.tensor([[1, 2, *([probe.IMAGE_TOKEN] * n), 5 if text == "first" else 6]])
        pos = torch.arange(inputs.shape[-1]).repeat(3, 1, 1)
        return SimpleNamespace(inputs=inputs, pos=pos, query=torch.zeros(n, 3584, dtype=torch.bfloat16),
                               shape=probe.GRID.shape, ref_n=0, qpos=torch.arange(2, 2+n), grid=[[1, 48, 48]])

    def generate(self, p, stim, keep):
        n = probe.GRID.n
        k = n if keep is None else len(keep)
        if keep is None:
            positions = p.pos
        else:
            indices = torch.cat((torch.tensor([0, 1]), p.qpos[keep], torch.tensor([n+2])))
            positions = p.pos.index_select(2, indices)
        s = -2.0 if stim.prompt == "first" and k == 72 else 1.0
        label, answer_id = ("Yes", 9454) if s > 0 else ("No", 2753)
        option_logits = [s, 0.0]
        return dict(n=n, k=k, grid=p.grid, reference_n=0, text_n=3, length=k+3,
                    selected=keep.tolist() if keep is not None else None,
                    selected_sha=tensor_hash(keep) if keep is not None else None,
                    position_hash=tensor_hash(positions), pre_position_hash=tensor_hash(p.pos),
                    input_hash=tensor_hash(p.inputs), visual_hash=tensor_hash(p.query),
                    first_hash=tensor_hash(torch.tensor(option_logits)), option_ids=[9454, 2753],
                    option_logits=option_logits, first_id=answer_id, generated_ids=[answer_id, 151645],
                    nt=2, stop="eos", raw_response=label, s=s, yes=s-3.0, no=-3.0, projection="last")


class FixturePanel:
    def __init__(self):
        self.quick = {"view"}
        self.by_view = {"view": [
            SimpleNamespace(question_id=f"question-{i}", kind="binary", prompt=text, labels=("Yes", "No"), limit=32)
            for i, text in enumerate(("first", "second"))
        ]}

    def load(self, name):
        assert name == "view"
        return Image.new("RGB", (1024, 1024))


class EpochProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = FixturePanel()
        cls.host = FixtureHost()
        models = {(head, epoch): (lambda query, grid, offset=i: torch.roll(
            torch.arange(probe.GRID.n, dtype=torch.float32), offset))
                  for i, (head, epoch) in enumerate(probe.CHECKPOINTS)}
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with patch.object(probe.runner, "generate", side_effect=lambda host, p, stim, keep, projection:
                              host.generate(p, stim, keep)):
                cls.item = probe.execute_view(cls.host, cls.host, models, cls.panel, "view", -.875, 0., folder)
            packed = folder / cls.item["artifact"]["name"]
            with gzip.open(packed, "rt", encoding="utf-8") as stream:
                cls.packed = json.load(stream)

    def test_full_roundtrip_and_replay_all_arms(self):
        rows, selections = epoch_io.check_view(self.item, self.packed, self.panel, -.875, 0.)
        self.assertEqual((self.item["initial"], self.item["repeats"], self.item["uncached"]), (50, 75, 25))
        self.assertEqual(list(selections), list(probe.CHECKPOINTS))
        self.assertEqual([len(selections["pointwise", 4]["keep"][d]) for d in (3, 8)], [192, 72])
        qid, answers, replays = rows[0]
        self.assertEqual(qid, "question-0")
        self.assertEqual(list(answers), list(probe.ARMS))
        self.assertEqual(list(replays), list(probe.ARMS))
        self.assertTrue(all(len(rows) == probe.REPEATS for rows in replays.values()))
        self.assertEqual(answers[probe.FULL]["k"], 576)
        self.assertEqual(answers["global", 140, 8]["k"], 72)
        self.assertEqual(rows[1][2], {})

    def test_changed_selection_cannot_match_stable_rank(self):
        packed = copy.deepcopy(self.packed)
        packed["selectors"]["pointwise-004"]["order"][:2] = [0, 1]
        with self.assertRaisesRegex(ValueError, "stable merger-grid ranking"):
            epoch_io.check_view(self.item, packed, self.panel, -.875, 0.)

    def test_rebound_position_hash_still_fails_input_checks(self):
        packed = copy.deepcopy(self.packed)
        row = packed["questions"][0]
        chosen = probe.arm_id(("global", 140, 8))
        answer = row["answers"][chosen]
        answer["position_hash"] = "b" * 64
        stim = self.panel.by_view["view"][0]
        with self.panel.load("view") as rgb:
            request = freeze_request("view", stim.question_id, rgb, stim.prompt)
        row["hashes"][chosen] = HostRecord._capture(request, chosen, answer).sha256
        with self.assertRaisesRegex(ValueError, "original visual positions changed"):
            epoch_io.check_view(self.item, packed, self.panel, -.875, 0.)

    def test_missing_replay_and_changed_original_request_are_rejected(self):
        packed = copy.deepcopy(self.packed)
        del packed["questions"][0]["replays"]["full"]
        with self.assertRaisesRegex(ValueError, "replay roster"):
            epoch_io.check_view(self.item, packed, self.panel, -.875, 0.)
        packed = copy.deepcopy(self.packed)
        packed["questions"][0]["request"]["prompt_sha256"] = "c" * 64
        with self.assertRaisesRegex(ValueError, "original prompt"):
            epoch_io.check_view(self.item, packed, self.panel, -.875, 0.)

    def test_pair_span_uses_frozen_pair_order(self):
        panel = SimpleNamespace(pairs={name: {"pair_id": name[0]} for name in ("a1", "a2", "b1", "b2")})
        roster = ["b1", "a1", "a2", "b2"]
        self.assertEqual(probe.span(panel, roster, 0, 1), ["b1", "b2"])
        self.assertEqual(probe.span(panel, roster, 1, 2), ["a1", "a2"])
        with self.assertRaisesRegex(ValueError, "nonempty"):
            probe.span(panel, roster, 1, 1)

    def test_load_jobs_requires_disjoint_complete_cover_and_keeps_canonical_view_order(self):
        panel = SimpleNamespace(sha="d" * 64)
        names = ["a", "b"]
        inputs = panel, names, -.875, 0., None, {}, {}, {}
        with patch.object(probe, "checked_inputs", return_value=inputs), patch.object(
                epoch_io, "verified_job", side_effect=[
                    ({"b": []}, {"b": 2}, {"pairs": [1, 2]}), ({"a": []}, {"a": 1}, {"pairs": [0, 1]})]):
            views, evidence = probe.load_jobs([("second", "hash"), ("first", "hash")])
        self.assertEqual(views, [("a", []), ("b", [])])
        self.assertEqual(evidence["selections"], {"a": 1, "b": 2})
        self.assertEqual([row["pairs"] for row in evidence["jobs"]], [[0, 1], [1, 2]])
        with patch.object(probe, "checked_inputs", return_value=inputs), patch.object(
                epoch_io, "verified_job", return_value=({"b": []}, {}, {"pairs": [1, 2]})):
            with self.assertRaisesRegex(ValueError, "Missing design views"):
                probe.load_jobs([("second", "hash")])
            with self.assertRaisesRegex(ValueError, "Overlapping"):
                probe.load_jobs([("second", "hash"), ("second", "hash")])


if __name__ == "__main__":
    unittest.main()
