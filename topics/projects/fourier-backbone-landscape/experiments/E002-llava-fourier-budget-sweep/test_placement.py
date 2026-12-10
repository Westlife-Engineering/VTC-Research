"""CPU-only checks for ordered, disjoint GPU pairs and the fixed layer split."""

import unittest
import json
import tempfile
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
from offline_tasks import LOCK, check_revision
from pipeline import protect_legacy_root, validate_measurement
from types import SimpleNamespace
from threading import Barrier, Event, Lock
from unittest.mock import patch

from dispatch import dispatch
from placement import fixed_loader, layer_map, paired_loader, verify_kv


class TuringPlacementTests(unittest.TestCase):
    def test_loader_separates_clip_and_restores_native_calls(self):
        class Llm:
            @classmethod
            def from_pretrained(cls, name, **opts):
                return opts

        class Clip(Llm):
            pass

        cuda = SimpleNamespace(device_count=lambda: 2, get_device_capability=lambda _: (7, 5))
        modules = {"torch": SimpleNamespace(cuda=cuda, float16="fp16"),
                   "transformers": SimpleNamespace(CLIPVisionModel=Clip),
                   "llava.model.language_model.llava_llama": SimpleNamespace(LlavaLlamaForCausalLM=Llm)}
        with patch.dict("sys.modules", modules), paired_loader():
            self.assertEqual(Llm.from_pretrained("llm", device_map="auto")["device_map"], layer_map())
            self.assertEqual(Clip.from_pretrained("clip", device_map="auto"),
                             dict(device_map={"": 0}, torch_dtype="fp16"))
        self.assertEqual(Llm.from_pretrained("llm"), {})
        self.assertEqual(Clip.from_pretrained("clip"), {})

    def test_single_3090_loader_and_projector(self):
        class Model:
            @classmethod
            def from_pretrained(cls, name, **opts):
                return opts

        class Clip(Model):
            pass

        cuda = SimpleNamespace(device_count=lambda: 1, get_device_capability=lambda _: (8, 6),
                               get_device_name=lambda _: "NVIDIA GeForce RTX 3090")
        modules = {"torch": SimpleNamespace(cuda=cuda, float16="fp16"),
                   "transformers": SimpleNamespace(CLIPVisionModel=Clip),
                   "llava.model.language_model.llava_llama": SimpleNamespace(LlavaLlamaForCausalLM=Model)}
        with patch.dict("sys.modules", modules), fixed_loader("single-3090", "query_abstractor"):
            mapping = Model.from_pretrained("llm", device_map="auto")["device_map"]
            self.assertEqual(set(mapping.values()), {0})
            self.assertIn("model.query_abstractor", mapping)
            self.assertNotIn("model.mm_projector", mapping)
            self.assertEqual(Clip.from_pretrained("clip", device_map="auto")["device_map"], {"": 0})
        self.assertEqual(Model.from_pretrained("llm"), {})

    def test_fp16_kv_shapes_and_bytes(self):
        class Cache:
            dtype = "fp16"
            shape = (1, 32, 7, 128)

            def __init__(self, ordinal):
                self.device = ("cuda", ordinal)

            def element_size(self):
                return 2

            def numel(self):
                return 32 * 7 * 128

        fake_torch = SimpleNamespace(device=lambda *parts: parts, float16="fp16")
        for layout in ("single-3090", "turing-pair"):
            with self.subTest(layout=layout), patch.dict("sys.modules", torch=fake_torch):
                pairs = [(Cache(int(layout == "turing-pair" and layer >= 16)),) * 2 for layer in range(32)]
                self.assertEqual(verify_kv(pairs, 7, "test", layout), 7 * 524288)
                with self.assertRaisesRegex(ValueError, "32 KV layers"):
                    verify_kv(pairs[:-1], 7, "test", layout)
                with self.assertRaisesRegex(ValueError, "layer 0"):
                    verify_kv(pairs, 8, "test", layout)
                pairs[0][0].device = ("cuda", 1)
                with self.assertRaisesRegex(ValueError, "layer 0"):
                    verify_kv(pairs, 7, "test", layout)

    def test_shared_reservations(self):
        cards = {c: Lock() for c in ("0", "1")}
        state = Lock()
        finished = []
        class Release:
            def __init__(self, lock): self.lock = lock
            def __enter__(self): return self
            def __exit__(self, *args): self.close()
            def close(self): self.lock.release()
        def reserve(c):
            return Release(cards[c]) if cards[c].acquire(blocking=False) else None
        def work(unit, pair):
            self.assertTrue(state.acquire(blocking=False))
            try:
                time.sleep(0.005)
                finished.append(pair)
            finally:
                state.release()
        def launch(order):
            dispatch([0, 1], order, lambda _: True, work, lambda: None, Event(),
                     reserve=reserve, width=2, poll=0.002)
        with ThreadPoolExecutor(2) as workers:
            list(workers.map(launch, [["0", "1"], ["1", "0"]]))
        self.assertEqual(sorted(finished), ["0,1", "0,1", "1,0", "1,0"])

    def test_legacy_root_read_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mark = root / "done.json"
            mark.write_text('{"fingerprint":"legacy"}')
            with self.assertRaisesRegex(ValueError, "read-only"):
                protect_legacy_root(root)
            self.assertEqual(mark.read_text(), '{"fingerprint":"legacy"}')

    def test_dataset_cache_revision(self):
        row = LOCK[1]
        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ", HF_DATASETS_CACHE=tmp):
            ds = SimpleNamespace(cache_files=[dict(filename=str(Path(tmp)/row["revision"]/"data.arrow"))])
            check_revision(ds, row)
            with self.assertRaisesRegex(ValueError, "Unexpected Arrow"):
                check_revision(ds, dict(row, revision="wrong"))

    def test_incomplete_measurement_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path/"measurement.json").write_text(json.dumps(dict(arm="vanilla", mode="clean",
                placement="single", length=16, profile_kind="formal")))
            (path/"measurement.csv").write_text("iteration,warmup,clean_ms\\n0,True,50\\n")
            with self.assertRaisesRegex(ValueError, "Incomplete timing"):
                validate_measurement(path, ("measure","vanilla","clean",16), "single", False, [])

    def test_quick_plan(self):
        text = subprocess.check_output([sys.executable, str(Path(__file__).with_name("pipeline.py")),
                                        "plan", "--quick", "--placement", "turing-pair"], text=True)
        for term in ("probe-vanilla", "smoke-f144", "measure-f144-segments-16"):
            self.assertIn(term, text)
        for term in ("calibrate-", "extend-", "f256"):
            self.assertNotIn(term, text)

    def test_fp16_partition(self):
        devices = layer_map()
        self.assertEqual([devices[f"model.layers.{i}"] for i in range(32)],
                         [0] * 16 + [1] * 16)
        for key in ("model.embed_tokens", "model.vision_tower", "model.mm_projector",
                    "model.norm", "lm_head"):
            self.assertEqual(devices[key], 0)

    def test_dynamic_pairs_reserve_both_cards(self):
        active, results = set(), []
        gate, lock = Barrier(2), Lock()

        def run(unit, assignment):
            cards = set(assignment.split(","))
            with lock:
                self.assertEqual(len(cards), 2)
                self.assertTrue(active.isdisjoint(cards))
                active.update(cards)
                results.append((unit, assignment))
            gate.wait(timeout=3)
            with lock:
                active.difference_update(cards)

        dispatch(range(4), list("01234"), lambda c: c != "1", run,
                 lambda: None, Event(), width=2, poll=0.001)
        self.assertEqual(sorted(u for u, _ in results), list(range(4)))
        self.assertTrue(all("1" not in group for _, group in results))

    def test_timing_pins_ordered_pair_even_on_resume(self):
        for pin, expected in [(None, "1,2"), ("2,1", "2,1")]:
            results = []
            dispatch(range(4), list("0123"), lambda c: c != "0",
                     lambda _, group: results.append(group), lambda: None, Event(),
                     width=2, serial=True, pinned=pin, poll=0.001)
            self.assertEqual(results, [expected] * 4)

    def test_one_card_cannot_start_pair(self):
        with self.assertRaises(ValueError):
            dispatch([1], ["0"], lambda c: True, None, lambda: None, Event(), width=2)


if __name__ == "__main__":
    unittest.main()
