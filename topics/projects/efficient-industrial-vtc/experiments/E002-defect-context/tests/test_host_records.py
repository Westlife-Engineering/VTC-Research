from dataclasses import replace
import json
from types import SimpleNamespace
import unittest

from PIL import Image
import torch

from diagnostics.host_records import HostRecord, freeze_request, prepare_query


class CpuHostFixture:
    """Exercise the real adapter signatures with CPU tensors and no model."""
    def __init__(self):
        self.calls = []

    def prepare(self, image, text, *, edge, check):
        self.calls.append(("prepare", edge, check))
        return SimpleNamespace(shape=(2, 3), query=torch.zeros((6, 4)),
                               qpos=torch.arange(10, 16), ref_n=0, grid=[[1, 4, 6]])

    def answer(self, prompt, keep, projection, *, limit, check):
        self.calls.append(("answer", projection, limit, check))
        return prompt.qpos if keep is None else prompt.qpos[keep]

    def options(self, prompt, labels):
        self.calls.append(("options", tuple(labels)))
        return [9454, 2753]

    def result(self, prompt, keep, generated, option_ids, *, detail):
        self.calls.append(("result", detail))
        selected = None if keep is None else keep.tolist()
        return dict(n=6, k=6 if keep is None else len(keep), selected=selected, grid=prompt.grid,
                    reference_n=0, position_fixture=generated.tolist(), option_ids=option_ids,
                    input_hash="1" * 64, visual_hash="2" * 64, pre_position_hash="3" * 64)


class HostRecordTests(unittest.TestCase):
    def setUp(self):
        self.host = CpuHostFixture()
        self.image = Image.new("RGB", (8, 5), (40, 80, 100))
        self.text = "Describe the fixture in one word."
        self.request = freeze_request("fixture-image", "fixture-prompt", self.image, self.text)

    def test_label_free_prepare_answer_result_and_json_roundtrip(self):
        prepared = prepare_query(self.host, self.request, self.image, self.text, edge=56)
        self.assertEqual(prepared.grid.source_hw, (5, 8))
        record = prepared.answer("short", (1, 4, 5), limit=1)
        self.assertEqual(self.host.calls, [("prepare", 56, True), ("answer", "last", 1, True), ("result", True)])
        roundtrip = HostRecord.from_dict(json.loads(json.dumps(record.to_dict())))
        self.assertEqual(roundtrip.result_for(self.request, "short")["position_fixture"], [11, 14, 15])
        self.assertEqual(roundtrip.result_for(self.request, "short")["selected"], [1, 4, 5])
        with self.assertRaisesRegex(ValueError, "different frozen request or arm"):
            roundtrip.result_for(self.request, "other")
        with self.assertRaisesRegex(ValueError, "different frozen request or arm"):
            roundtrip.result_for(replace(self.request, question_id="other"), "short")
        full = prepared.answer("full", None, options=("Yes", "No"), limit=1)
        self.assertEqual(full.result_for(self.request, "full")["option_ids"], [9454, 2753])
        self.assertIsNone(full.result_for(self.request, "full")["selected"])
        self.assertIn(("options", ("Yes", "No")), self.host.calls)

    def test_changed_rgb_or_prompt_fail_before_prepare(self):
        changed = self.image.copy()
        changed.putpixel((1, 1), (1, 2, 3))
        with self.assertRaisesRegex(ValueError, "differs from the frozen request"):
            prepare_query(self.host, self.request, changed, self.text)
        with self.assertRaisesRegex(ValueError, "differs from the frozen request"):
            prepare_query(self.host, self.request, self.image, self.text + " ")
        self.assertEqual(self.host.calls, [])

    def test_partial_envelope_transplant_fails_checksum(self):
        prepared = prepare_query(self.host, self.request, self.image, self.text, edge=56)
        full = prepared.answer("full", None, limit=1).to_dict()
        short = prepared.answer("short", (1, 4, 5), limit=1).to_dict()
        with self.assertRaisesRegex(ValueError, "envelope checksum"):
            HostRecord.from_dict(full | {"result": short["result"]})
        changed = full["request"] | {"question_id": "different-prompt"}
        with self.assertRaisesRegex(ValueError, "envelope checksum"):
            HostRecord.from_dict(full | {"request": changed})
